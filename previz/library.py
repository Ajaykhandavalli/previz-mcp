"""Named motion-capture moves (CMU Graphics Lab Motion Capture Database, free for commercial use).

Each move: a BVH file in the CMU mirror, where its good part starts, whether it travels,
and plain-English tags so an LLM can find it with search_moves.
"""
import json
import math
import os
import re

MOCAP = os.environ.get("PREVIZ_MOCAP", "/opt/cmu-mocap/data")

MOVES = {
    # standing (base for custom moves: real idle sway, breathing, weight shifts)
    "stand": dict(file="082/82_08.bvh", start=0.3, duration=8.0, travel=False, loop=True, fix={"head_lock": 0.85},
                  tags="stand idle still wait neutral base custom pose", desc="Standing still, relaxed (8 s, loops). Base for custom poses"),
    # walking
    "confident_walk": dict(file="082/82_09.bvh", start=6.0, duration=4.2, travel=True,
                           tags="walk model catwalk confident stride street", desc="Confident fashion walk toward the facing direction"),
    "casual_walk": dict(file="082/82_08.bvh", start=9.6, duration=4.5, travel=True,
                        tags="walk casual stroll relaxed", desc="Relaxed everyday walk"),
    # running
    "walk_to_run": dict(file="127/127_04.bvh", start=1.25, travel=True,
                        tags="run sprint flee escape start running walk", desc="A couple of steps, then breaks into a run"),
    "run": dict(file="127/127_03.bvh", start=0.4, travel=True,
                tags="run sprint flee escape jog", desc="Running straight ahead (about 2.4 s)"),
    "run_and_turn": dict(file="139/139_10.bvh", start=0.0, travel=True,
                         tags="run turn around chase", desc="Runs, then turns around"),
    # reactions
    "scared_look": dict(file="079/79_73.bvh", start=0.6, travel=False,
                        tags="scared startled shocked afraid worried react look flinch", desc="Startled, frightened reaction on the spot"),
    "startled_step": dict(file="142/142_16.bvh", start=1.8, travel=False,
                          tags="scared startled step back nervous worried react", desc="Nervous startled steps, mostly on the spot"),
    "duck_cover": dict(file="077/77_09.bvh", start=0.0, travel=False,
                       tags="duck cover crouch hide explosion protect head", desc="Ducks and covers"),
    "happy_laugh": dict(file="079/79_69.bvh", start=0.0, travel=False,
                        tags="laugh happy joy smile", desc="Laughing"),
    # grooming / lifestyle
    "adjust_hair": dict(file="081/81_18.bvh", start=0.6, duration=6.0, travel=False,
                        tags="hair adjust touch fix model pose", desc="Adjusts her hair"),
    "hair_touch": dict(file="081/81_01.bvh", start=0.0, duration=7.0, travel=False,
                       tags="hair touch flip model pose", desc="Touches / flips hair"),
    "comb_hair": dict(file="079/79_84.bvh", start=0.0, travel=False,
                      tags="comb hair brush mirror morning routine", desc="Combs hair, wide stance"),
    "phone_call": dict(file="079/79_36.bvh", start=0.0, travel=False,
                       tags="phone call talk cellphone", desc="Talks on a phone"),
    # martial arts
    "karate_roundhouse": dict(file="135/135_07.bvh", start=3.1, travel=False,
                              tags="karate kick roundhouse mawashi geri fight martial arts", desc="Roundhouse kicks from a fighting stance"),
    "karate_front_kick": dict(file="135/135_04.bvh", start=0.0, travel=False,
                              tags="karate kick front mae geri fight martial arts", desc="Front kicks"),
    "karate_kata": dict(file="135/135_06.bvh", start=0.0, travel=True,
                        tags="karate kata form heian shodan martial arts", desc="Heian Shodan kata (moves around)"),
    "karate_side_kick": dict(file="135/135_11.bvh", start=0.0, travel=False,
                             tags="karate kick side yoko geri fight martial arts", desc="Side kicks"),
}

SUBJECTS = sorted({m["file"].split("/")[0] for m in MOVES.values()})

# Mesh2Motion human animations (mesh2motion.org, CC0), baked by tools/m2m_bake.py into previz/m2m/.
M2M_DIR = os.path.join(os.path.dirname(__file__), "m2m")
M2M_WORDS = {"rm": "", "fwd": "forward", "rec": "recover", "pickup": "pick up", "fold": "folded crossed",
             "fighting": "fight boxing", "kick": "kick fight martial arts", "punch": "punch fight boxing",
             "death": "die dead fall", "hit": "hit hurt react", "sword": "sword weapon", "pistol": "pistol gun weapon",
             "rifle": "rifle gun weapon", "idle": "idle stand", "sitting": "sit chair", "sit": "sit"}


def _m2m_moves():
    try:
        idx = json.load(open(os.path.join(M2M_DIR, "moves.json")))
    except Exception:
        return {}
    out = {}
    for name, m in idx["moves"].items():
        words = name.split("_")
        extra = " ".join(M2M_WORDS.get(w, "") for w in words)
        kind = "loops" if m["loop"] else "one-shot"
        desc = f"{m['source'].replace('_', ' ')} (Mesh2Motion {kind}"
        desc += f", moves {abs(m['synthetic_speed'][1]):.1f} m/s" if m.get("synthetic_speed") else ""
        out[name] = dict(file="m2m:" + name, start=0.0, travel=bool(m["travels"]), loop=bool(m["loop"]),
                         cycle=bool(m["loop"]), source="mesh2motion",
                         tags=" ".join([" ".join(words), extra, " ".join(m.get("tags", [])), "mesh2motion"]).strip(),
                         desc=desc + ")")
    return out


for _k, _v in _m2m_moves().items():
    MOVES.setdefault(_k if _k not in MOVES else _k + "_m2m", _v)
CUSTOM_DIR = os.path.join(os.environ.get("PREVIZ_DATA", "/data"), "moves")
NAME_OK = re.compile(r"^[a-z][a-z0-9_]{2,40}$")


def custom_moves():
    """Saved custom moves: {name: definition} from PREVIZ_DATA/moves/*.json."""
    out = {}
    if os.path.isdir(CUSTOM_DIR):
        for fn in sorted(os.listdir(CUSTOM_DIR)):
            if fn.endswith(".json"):
                try:
                    d = json.load(open(os.path.join(CUSTOM_DIR, fn)))
                    out[d["name"]] = d
                except Exception:
                    pass
    return out


def get(name):
    """Move metadata; a custom move inherits file/start/travel from its base and carries its layers."""
    if name in MOVES:
        return dict(MOVES[name])
    d = custom_moves().get(name)
    if d is None:
        return None
    base = dict(MOVES[d["base"]])
    base.update(custom=True, base=d["base"], layers=d.get("layers", []), desc=d.get("desc", ""), tags=d.get("tags", ""))
    for k in ("speed", "loop", "reverse", "duration", "skip"):
        if k in d:
            base[k] = d[k]
    if "loop" in d and not d["loop"]:
        base["cycle"] = False
    if "skip" in d:
        base["start"] = base["start"] + float(d["skip"])
    return base


def exists(name):
    return get(name) is not None


def path(name):
    f = get(name)["file"]
    if f.startswith("m2m:"):
        return os.path.join(M2M_DIR, "human.npz") + "#" + f[4:]
    return os.path.join(MOCAP, f)


def save_custom(d):
    """Validate and store a custom move definition. Returns the stored definition."""
    from . import rig
    name = str(d.get("name", ""))
    if not NAME_OK.match(name):
        raise ValueError("name must be 3-41 characters: lowercase letters, digits and _ (start with a letter)")
    if name in MOVES:
        raise ValueError(f"'{name}' is a built-in move; pick another name")
    base = d.get("base", "stand")
    if base not in MOVES:
        raise ValueError(f"base must be a built-in move (e.g. stand). Unknown: {base}")
    rig.expand(d.get("layers", []))       # raises on bad keys
    keep = {k: d[k] for k in ("name", "base", "layers", "desc", "tags", "speed", "loop", "reverse", "duration", "skip") if k in d}
    if isinstance(keep.get("tags"), (list, tuple)):
        keep["tags"] = " ".join(str(x) for x in keep["tags"])
    keep["base"] = base
    keep.setdefault("desc", "Custom move")
    if name not in custom_moves() and len(custom_moves()) >= 500:
        raise ValueError("500 custom moves saved already")
    os.makedirs(CUSTOM_DIR, exist_ok=True)
    json.dump(keep, open(os.path.join(CUSTOM_DIR, name + ".json"), "w"), indent=1)
    return keep


def _stats(name):
    """Length, travel and turn of a move, from its BVH (cached)."""
    from .bvh import Clip, NAMES
    m = MOVES[name]
    c = Clip(path(name), start=m["start"], duration=m.get("duration"))
    i, j = NAMES.index("r_hip"), NAMES.index("l_hip")
    hip = lambda t: (c.points(t)[0][i] + c.points(t)[0][j]) / 2
    h0, h1 = hip(0.0), hip(c.duration - 0.01)
    d = h1 - h0
    return dict(length_s=round(c.duration, 2), travel_m=round(float(math.hypot(d[0], d[2])), 2))


def _tag_text(t):
    return " ".join(str(x) for x in t) if isinstance(t, (list, tuple)) else str(t or "")


def catalog(cache=None):
    cache = cache or os.environ.get("PREVIZ_MOVES_CACHE", "/tmp/previz_moves.json")
    data = {}
    if os.path.exists(cache):
        try:
            data = json.load(open(cache))
        except Exception:
            data = {}
    changed = False
    for k in MOVES:
        if k not in data:
            try:
                data[k] = _stats(k)
            except Exception as e:
                data[k] = dict(error=str(e)[:120])
            changed = True
    if changed:
        try:
            json.dump(data, open(cache, "w"))
        except Exception:
            pass
    out = []
    for k, m in MOVES.items():
        out.append(dict(name=k, desc=m["desc"], tags=m["tags"], travels=m["travel"], **data.get(k, {})))
    from . import rig
    for k, d in custom_moves().items():
        try:
            last = max([float(x["t"]) for x in rig.expand(d.get("layers", []))] or [0])
        except Exception:
            last = 0
        b = MOVES[d["base"]]
        row = dict(name=k, desc=d.get("desc", ""), tags=(_tag_text(d.get("tags")) + " custom").strip(),
                   travels=b["travel"], custom=True, base=d["base"], length_s=round(last + 0.5, 2))
        if d.get("loop", b.get("loop")):
            row["holds"] = "keeps going (the base loops), so it fits any length"
        out.append(row)
    return out


def search(query="", limit=12):
    words = [w for w in query.lower().replace(",", " ").split() if w]
    rows = catalog()
    if not words:
        return rows[:limit]
    scored = []
    for r in rows:
        hay = (r["name"].replace("_", " ") + " " + r["tags"] + " " + r["desc"]).lower()
        s = sum(1 for w in words if w in hay)
        if s:
            scored.append((s, r))
    scored.sort(key=lambda x: -x[0])
    return [r for _, r in scored[:limit]]
