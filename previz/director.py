"""AI director for Previz Studio: a person types what should happen ("from 1 s to 5 s she waves, then
walks to the window") and an LLM rewrites the shot recipe.

The service never holds an API key. The n8n proxy does the model call:
  1. POST /director/prompt  {instruction, recipe, actor?, t?, history?, problems?, project?, provider?, model?}
     -> {"provider": "wavespeed" | "openrouter", "request": OpenAI-style chat body}
  2. n8n sends the request to that service (WaveSpeed LLM or OpenRouter) with its own stored credential
  3. POST /director/parse   {completion, request}  -> {say, recipe, problems}
The Studio applies the recipe, runs the scene check, and sends problems back for one auto-fix.
"""
import copy
import json
import os
import re

from . import assets, catalog, library, rig
from .sets import SETS

PROVIDERS = {   # the n8n proxy calls the service with its own stored key
    "wavespeed": {"model": os.environ.get("PREVIZ_DIRECTOR_WAVESPEED_MODEL", "minimax/minimax-m4"),
                  "label": "MiniMax M4 (WaveSpeed)"},
    "openrouter": {"model": os.environ.get("PREVIZ_DIRECTOR_MODEL", "x-ai/grok-4.7"), "label": "Grok 4.7 (OpenRouter)"},
}
PROVIDER = os.environ.get("PREVIZ_DIRECTOR_PROVIDER", "wavespeed")
EFFORT = os.environ.get("PREVIZ_DIRECTOR_EFFORT", "low")   # thinking effort: low is ~10x cheaper and faster
MAX_INSTRUCTION = 4000
MAX_HISTORY = 6
MODEL_OK = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:/@+-]{1,120}$")   # any model id the chosen service offers

RULES = """You are the scene assistant inside Previz Studio, a grey-box previz tool. A director tells you in
plain words what should happen in the shot, often by time ("from second 1 to 5 she waves, then walks to the
window"). You rewrite the shot recipe (JSON) so the 3D preview does exactly that. The recipe guide, the motion
library and the current recipe follow.

Answer with ONE JSON object and nothing else:
{"say": "1-3 short plain sentences: what you changed, by second", "recipe": { the complete new recipe }}

Rules:
1. Change only what the director asked for. Keep every other actor, move, prop, set piece and camera setting
   exactly as it is. Return the whole recipe, not a diff.
2. Shot time vs move time: an actor's moves play one after another; each move starts at its "at" (shot
   seconds). Layer keys inside a move use "t" = seconds FROM THAT MOVE'S START (t = shot second - move at).
   Example: "from 2 s to 4 s she waves" with a move starting at 1.5 -> {"t": 0.5, "gesture": "wave_r"}, or
   start a new move {"move": "stand", "at": 2, "layers": [{"t": 0, "gesture": "wave_r"}]}.
3. Prefer a motion-capture move from the library when one fits (walks, runs, laugh, phone call, karate ...).
   Use "stand" plus layers for poses and gestures, and add layers on top of mocap moves for head/arm details.
   Only use move, set, pose, gesture, anchor and hand-shape names that appear below. Saved custom moves
   (marked custom) work like built-in ones.
4. "Walk to X": use a walk move with "face" toward X; it travels in the facing direction about 1.2-1.4 m/s.
   Put the next move's "at" when she should arrive. Keep actors inside the set. People can be as close as real
   people get: about 1 m for talking, 0.5-0.7 m for a handshake or close talk, 0.25-0.35 m between hips for a hug,
   slow dance, kiss or grapple (face each other). Only bodies passing through each other is an error.
5. If the action needs more time than "duration", raise duration (max 15) and say so.
6. Camera requests ("push in", "follow her", "whip pan to the car") go in "camera" (keys or a preset).
7. Whole-body action is always possible, even with no mocap move for it: jumping, hopping, spinning, flips,
   cartwheels, falling, lying down, getting up, kneeling, sitting on the floor, being lifted, floating, flying,
   walking backward. Use the gestures and poses below (jump, hop, spin, fall_back, fall_forward, lie_down,
   get_up, kneel_down, sit_down_floor, stumble, cartwheel, backflip; poses lying_back, lying_front,
   lying_side, kneel, kneel_one, sit_floor, airborne, upside_down), the "root" control (moves and tips the
   whole body: up, forward, left, turn, pitch, roll, pivot), and "reverse": true on any move to play it
   backwards (a walk becomes a backward walk). Combine and key them freely. Never refuse a motion because the
   library lacks it: build it from keys.
8. If the request is unclear, make the most likely choice and say what you assumed. Only if something truly
   cannot be shown with these tools, do the closest version and say what differs.
9. If "problems" from the last check are given, fix them first and say what you fixed.
9b. Each actor may have "figure": the low-poly body Studio shows (it does not change the guide videos). Set it when
   the director describes who a person is ("a doctor", "a police officer", "a clown"): {FIGURES}.
10. Props and places: the catalog has about 1,100 grey-box props and 400 ready sets. When the director names a
   place ("in a cafe", "at the beach", "in her kitchen"), switch "set" to the best catalog set from
   "catalog_sets" in the message (or a built-in set), and move actors to its marks. When the director names
   objects ("a sofa", "two chairs", "a red car"), add catalog props from "catalog_props" in the message to
   set.add: {"type": "<prop name>", "at": [x, y] (floor point under its centre) or [x, y, z] (z = height of its
   base, e.g. a table top), "rot": deg, "name": "short_name"}. At rot 0 a prop's front faces the camera (-y);
   rot 180 faces away; 90 turns it to face +x. "size" is [width, depth, height] in m: put a prop against a back
   wall at y = wall y - depth/2, keep 0.3 m+ clear of actors' paths, and set z on top of a table to place
   things on it. Remove set objects by name with set.remove. Use only prop names given in the message (or
   box/cylinder). A plain colour or material word ("red", "wooden") is for the video prompt only.
"""


def _moves_text():
    lines, m2m = [], []
    for m in library.catalog():
        if "mesh2motion" in m.get("tags", "") and not m.get("custom"):
            flag = "~" if m.get("travels") else ""
            m2m.append(f"{m['name']}{flag} {m.get('length_s', 0):.1f}s")
            continue
        kind = "custom, base " + m.get("base", "") if m.get("custom") else ("travels" if m.get("travels") else "in place")
        ln = m.get("length_s")
        lines.append(f"- {m['name']}: {m.get('desc', '')} ({kind}{', %.1f s' % ln if ln else ''})")
    if m2m:
        lines.append("Mesh2Motion clips (game-style animations with real fingers; name, ~ = travels, length; walks, "
                     "runs and other cycles repeat smoothly with \"loop\": true, the rest play once and hold):\n"
                     + ", ".join(m2m))
    return "\n".join(lines)


def _figures_text():
    try:
        f = json.load(open(os.path.join(os.path.dirname(__file__), "m2m", "figures.json")))["figures"]
        return "; ".join(f"{k} ({v})" for k, v in f.items())
    except Exception:
        return "(none)"


def _sets_text():
    out = []
    for k, s in SETS.items():
        marks = ", ".join(f"{n} {v}" for n, v in (s.get("marks") or {}).items())
        out.append(f"- {k}: {s.get('desc', '')} Size {s.get('size', '?')}. Marks: {marks}")
    return "\n".join(out)


def _catalog_text():
    cats = catalog.categories()
    tn = sorted(catalog.T)
    return ("Props by category (count): " + ", ".join(f"{c['category']} ({c['count']})" for c in cats) + ".\n"
            "Catalog set names (each also comes as _small, _large, _busy, _minimal and _flipped): " + ", ".join(tn) + ".\n"
            "The message lists the props and sets that match the director's words (catalog_props, catalog_sets) and the "
            "objects of the current catalog set (current_set_objects).")


def _catalog_context(recipe, instr, history):
    """Catalog props and sets that fit the director's words, plus where things are in the current catalog set."""
    words = instr + " " + " ".join(h.get("content", "")[:300] for h in history[-2:] if isinstance(h, dict) and h.get("role") == "user")
    props, sets = catalog.mentioned(words, max_props=30, max_sets=5)
    out = {"catalog_props": [f"{p['name']} {p['size']}" for p in props],
           "catalog_sets": []}
    seen = set()
    for x in sets:
        tn = catalog.SET_NAMES[x["name"]][0]
        desc = x["desc"] if tn not in seen else x["desc"][len(catalog.T[tn]["desc"]):].strip() or "variant"
        seen.add(tn)
        out["catalog_sets"].append(f"{x['name']}: {desc} {x['size']}. Marks {x['marks']}")
    s = recipe.get("set", "empty")
    sname = s if isinstance(s, str) else (s or {}).get("name", "")
    if catalog.set_has(sname):
        sp = catalog.set_spec(sname)
        objs = []
        for p in sp["pieces"]:
            if p["name"] in ("floor", "ground"):
                continue
            at = [round(v, 2) for v in p["at"]]
            objs.append(f"{p['name']} ({p['type']}) at {at}" + (f" rot {p['rot']:g}" if p.get("rot") else ""))
        out["current_set_objects"] = objs[:80]
        out["current_set_marks"] = sp["marks"]
    return out


def _library_text(project):
    out = []
    for kind in ("characters", "props", "sets"):
        items = assets.list_items(kind, project)
        if items:
            out.append(f"Saved {kind}: " + "; ".join(f"{i['name']} ({i.get('desc') or ''})".replace(" ()", "")
                                                       for i in items[:60]))
    return "\n".join(out) or "No saved characters, props or sets."


def _poses_text():
    return "\n".join([
        rig.__doc__.strip(),
        "Poses: " + ", ".join(f"{k} ({v['desc']})" for k, v in rig.POSES.items()),
        "Gestures: " + ", ".join(f"{k} ({v['desc']})" for k, v in rig.GESTURES.items()),
        "Hand shapes: " + ", ".join(rig.SHAPES),
        "Reach anchors: " + ", ".join(rig.ANCHORS),
        "Limits: " + ", ".join(f"{g}.{k} {lo}..{hi}" for (g, k), (lo, hi) in rig.LIMITS.items()),
    ])


def _guide():
    return open(os.path.join(os.path.dirname(__file__), "RECIPE.md")).read()


def build_request(body):
    """Chat request for one director instruction: {"provider", "request"}."""
    instr = str(body.get("instruction", "")).strip()
    if not instr:
        raise ValueError("instruction is empty")
    if len(instr) > MAX_INSTRUCTION:
        raise ValueError(f"instruction is too long (max {MAX_INSTRUCTION} characters)")
    recipe = body.get("recipe")
    if not isinstance(recipe, dict):
        raise ValueError("recipe must be the current shot recipe (an object)")
    project = body.get("project") or None
    system = "\n\n".join([
        RULES.replace("{FIGURES}", _figures_text()),
        "## Recipe guide\n" + _guide(),
        "## Custom motion controls\n" + _poses_text(),
        "## Motion library (move names)\n" + _moves_text(),
        "## Ready-made sets\n" + _sets_text(),
        "## Prop and set catalog\n" + _catalog_text(),
        "## Saved library for this project\n" + _library_text(project),
    ])
    msgs = [{"role": "system", "content": system}]
    for h in (body.get("history") or [])[-MAX_HISTORY:]:
        if isinstance(h, dict) and h.get("role") in ("user", "assistant") and isinstance(h.get("content"), str):
            msgs.append({"role": h["role"], "content": h["content"][:2000]})
    ctx = {"current_recipe": recipe}
    if body.get("actor"):
        ctx["selected_actor"] = body["actor"]
    if body.get("t") is not None:
        ctx["playhead_seconds"] = round(float(body["t"]), 2)
    if body.get("problems"):
        ctx["problems"] = [str(p)[:400] for p in body["problems"]][:12]
    ctx.update(_catalog_context(recipe, instr, body.get("history") or []))
    msgs.append({"role": "user", "content": json.dumps(ctx) + "\n\nDirector: " + instr})
    effort = body.get("effort") if body.get("effort") in ("low", "medium", "high") else EFFORT
    provider = body.get("provider") if body.get("provider") in PROVIDERS else PROVIDER
    model = str(body.get("model") or "").strip() or PROVIDERS[provider]["model"]
    if not MODEL_OK.match(model):
        raise ValueError("model must be a model id such as minimax/minimax-m4 or x-ai/grok-4.7")
    req = {"model": model, "messages": msgs, "temperature": 0.3,
           "response_format": {"type": "json_object"}}
    if provider == "openrouter":
        req["reasoning"] = {"effort": effort}
    else:
        req["reasoning_effort"] = effort
    return {"provider": provider, "request": req}


def _json_from(text):
    text = re.sub(r"<think>.*?</think>", "", text or "", flags=re.S).strip()
    m = re.search(r"```(?:json)?\s*(\{.*\})\s*```", text, re.S)
    if m:
        text = m.group(1)
    i, j = text.find("{"), text.rfind("}")
    if i < 0:
        raise ValueError("the model did not answer with JSON")
    return _loads_lenient(text[i:j + 1] if j > i else text[i:])


_CLOSE = {"{": "}", "[": "]"}


def _loads_lenient(t):
    """json.loads that mends the slips models make: a missing comma, a stray trailing comma, an unescaped quote
    inside a string, comments, smart quotes, a cut-off end, extra text after the object."""
    t = t.replace("\u201c", '"').replace("\u201d", '"')
    t = re.sub(r"(?m)^\s*//.*$", "", t)
    first = None
    for _ in range(80):
        try:
            return json.loads(t)
        except json.JSONDecodeError as e:
            first = first or e
            p, msg = e.pos, e.msg
            prev = len(t[:p].rstrip()) - 1          # last non-space character before the error
            if msg.startswith("Extra data"):
                t = t[:p]
            elif msg.startswith("Illegal trailing comma"):
                t = t[:prev] + t[prev + 1:] if prev >= 0 and t[prev] == "," else t[:p] + t[p + 1:]
            elif msg.startswith("Expecting ',' delimiter") and p >= len(t.rstrip()):
                t = _close(t)
            elif msg.startswith("Expecting ',' delimiter"):
                if (prev >= 0 and t[prev] == '"' and t[p] not in '"{[]}-0123456789,:'
                        and not re.match(r"(true|false|null)\b", t[p:])):
                    t = t[:prev] + '\\"' + t[prev + 1:]      # a quote inside a string: escape it
                else:
                    t = t[:p] + "," + t[p:]
            elif msg.startswith("Expecting property name") or msg.startswith("Expecting value"):
                if prev >= 0 and t[prev] == ",":
                    t = t[:prev] + t[prev + 1:]           # trailing comma
                elif p >= len(t.rstrip()):
                    t = _close(t)
                else:
                    break
            elif msg.startswith("Expecting ':' delimiter") and prev >= 0 and t[prev] == '"':
                t = t[:prev] + '\\"' + t[prev + 1:]
            elif msg.startswith("Unterminated string"):
                t = _close(t + '"')
            elif msg.startswith("Invalid control character"):
                t = t[:p] + {"\n": "\\n", "\t": "\\t", "\r": ""}.get(t[p], " ") + t[p + 1:]
            else:
                break
    raise first


def _close(t):
    """Close every bracket a cut-off answer left open."""
    stack, ins, esc = [], False, False
    for ch in t:
        if ins:
            esc = (ch == "\\" and not esc)
            if ch == '"' and not esc:
                ins = False
            continue
        if ch == '"':
            ins = True
        elif ch in "{[":
            stack.append(_CLOSE[ch])
        elif ch in "}]" and stack:
            stack.pop()
    return t.rstrip().rstrip(",") + ("\"" if ins else "") + "".join(reversed(stack))


def check(recipe):
    """Quick checks without Blender (names exist, numbers in range). The Studio runs the full scene check."""
    probs = []
    if not isinstance(recipe, dict):
        return ["recipe is not an object"]
    d = recipe.get("duration", 8)
    if not isinstance(d, (int, float)) or not 2 <= d <= 15:
        probs.append("duration must be 2-15 seconds")
    s = recipe.get("set", "empty")
    sname = s if isinstance(s, str) else (s or {}).get("name", "empty")
    if sname not in SETS and not catalog.set_has(sname) and not assets.get("sets", sname):
        probs.append(f"unknown set '{sname}'")
    if isinstance(s, dict):
        for a in s.get("add") or []:
            t = (a or {}).get("type", "box") if isinstance(a, dict) else None
            if t is None:
                probs.append("set.add items must be objects")
            elif t not in ("box", "cylinder") and not catalog.has(t):
                near = [x["name"] for x in catalog.search_props(str(t).replace("_", " "), limit=4)]
                probs.append(f"set.add: unknown prop '{t}'" + (f" (try {', '.join(near)})" if near else ""))
            elif "at" not in a:
                probs.append(f"set.add '{a.get('name', t)}' needs 'at'")
    actors = recipe.get("actors")
    if not isinstance(actors, list) or not actors:
        probs.append("actors must be a non-empty list")
        return probs
    for a in actors:
        if not isinstance(a, dict):
            probs.append("each actor must be an object")
            continue
        nm = a.get("name", "?")
        moves = a.get("moves") or []
        if not isinstance(moves, list) or not moves:
            probs.append(f"{nm}: needs at least one move")
            continue
        last = -1.0
        for m in moves:
            if not isinstance(m, dict):
                probs.append(f"{nm}: a move must be an object")
                continue
            if not library.exists(str(m.get("move", ""))):
                probs.append(f"{nm}: unknown move '{m.get('move')}'")
            at = m.get("at", 0)
            if isinstance(at, (int, float)):
                if at < last:
                    probs.append(f"{nm}: moves must be in time order ('{m.get('move')}' at {at} s)")
                last = at
            if m.get("layers"):
                try:
                    rig.expand(m["layers"])
                except ValueError as e:
                    probs.append(f"{nm} / {m.get('move')}: {e}")
    return probs


def parse(body):
    """Read the model's answer. Returns {say, recipe, problems, model, usage}."""
    comp = body.get("completion") or {}
    if isinstance(comp, str):
        try:
            comp = json.loads(comp)
        except Exception:
            comp = {"choices": [{"message": {"content": comp}}]}
    if comp.get("error"):
        e = comp["error"]
        raise ValueError("model error: " + (e.get("message") if isinstance(e, dict) else str(e))[:400])
    try:
        text = comp["choices"][0]["message"]["content"]
    except Exception:
        raise ValueError("the model sent no answer")
    try:
        out = _json_from(text)
    except Exception as e:
        raise ValueError(f"could not read the model's answer ({e})")
    recipe = out.get("recipe")
    say = str(out.get("say") or "").strip()[:1500] or "Updated the shot."
    if not isinstance(recipe, dict):
        return {"say": say, "recipe": None, "problems": [], "model": comp.get("model"), "usage": comp.get("usage")}
    recipe = copy.deepcopy(recipe)
    return {"say": say, "recipe": recipe, "problems": check(recipe), "model": comp.get("model"),
            "usage": comp.get("usage")}
