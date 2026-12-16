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

from . import assets, library, rig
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
   Put the next move's "at" when she should arrive. Keep actors 0.6 m+ apart and inside the set.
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
"""


def _moves_text():
    lines = []
    for m in library.catalog():
        kind = "custom, base " + m.get("base", "") if m.get("custom") else ("travels" if m.get("travels") else "in place")
        ln = m.get("length_s")
        lines.append(f"- {m['name']}: {m.get('desc', '')} ({kind}{', %.1f s' % ln if ln else ''})")
    return "\n".join(lines)


def _sets_text():
    out = []
    for k, s in SETS.items():
        marks = ", ".join(f"{n} {v}" for n, v in (s.get("marks") or {}).items())
        out.append(f"- {k}: {s.get('desc', '')} Size {s.get('size', '?')}. Marks: {marks}")
    return "\n".join(out)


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
        RULES,
        "## Recipe guide\n" + _guide(),
        "## Custom motion controls\n" + _poses_text(),
        "## Motion library (move names)\n" + _moves_text(),
        "## Ready-made sets\n" + _sets_text(),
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
    if i < 0 or j < i:
        raise ValueError("the model did not answer with JSON")
    return json.loads(text[i:j + 1])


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
    if sname not in SETS and not assets.get("sets", sname):
        probs.append(f"unknown set '{sname}'")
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
