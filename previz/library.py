"""Named motion-capture moves (CMU Graphics Lab Motion Capture Database, free for commercial use).

Each move: a BVH file in the CMU mirror, where its good part starts, whether it travels,
and plain-English tags so an LLM can find it with search_moves.
"""
import json
import math
import os

MOCAP = os.environ.get("PREVIZ_MOCAP", "/opt/cmu-mocap/data")

MOVES = {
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


def path(name):
    return os.path.join(MOCAP, MOVES[name]["file"])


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
