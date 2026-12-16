"""Shot recipe (JSON) -> Blender grey-box scene -> checks report and depth / pose / combo guide videos.

World coordinates in a recipe are Blender metres: x right, y away from the default camera, z up.
Internally the motion-capture code uses "maya" axes (x right, y up, z toward the camera); B() converts.
"""
import json
import math
import os
import shutil
import subprocess

import bpy
import numpy as np
from mathutils import Vector
from bpy_extras.object_utils import world_to_camera_view
from PIL import Image, ImageChops

from .bvh import Clip, NAMES, XNAMES, FACE, _rot
from .draw import draw_pose, draw_hands
from .scene import B, _clear, _depth_material, build_set, build_body, pose_body, _box, _cyl, make_camera, CAMERA_MOVES
from . import assets, library, rig
from .sets import SETS
from . import catalog
from . import body as figbody

HIP_R, HIP_L = NAMES.index("r_hip"), NAMES.index("l_hip")
# hand props: shape, size in metres. box size = (across the palm, along the fingers, thickness)
PROPS = {
    "phone": dict(shape="box", size=(0.072, 0.148, 0.009), desc="smartphone held in the palm"),
    "book": dict(shape="box", size=(0.15, 0.22, 0.03), desc="book or tablet held in the palm"),
    "cup": dict(shape="cyl", r=0.042, h=0.11, desc="coffee cup gripped in the hand"),
    "bottle": dict(shape="cyl", r=0.034, h=0.24, desc="water bottle gripped in the hand"),
    "bag": dict(shape="hang", size=(0.30, 0.12, 0.22), desc="handbag hanging from the hand"),
    "box": dict(shape="box", size=None, desc="a held object (box)"),
}
SIZES = {"720x1280", "1280x720", "720x720", "576x1024", "1024x576", "768x1344", "1344x768"}


class RecipeError(ValueError):
    pass


def _smooth(t):
    t = min(1.0, max(0.0, t))
    return t * t * (3 - 2 * t)


def _hip(body):
    return (body[HIP_R] + body[HIP_L]) / 2


def _yaw_to(src_xy, dst_xy):
    """Yaw (deg) that faces from src to dst. 0 = facing -y (toward the default camera), + turns toward +x."""
    dx, dy = dst_xy[0] - src_xy[0], dst_xy[1] - src_xy[1]
    if abs(dx) + abs(dy) < 1e-6:
        return 0.0
    return math.degrees(math.atan2(dx, -dy))


# ---------------------------------------------------------------- catalog sets and props (previz/catalog.py)

def _prop_mesh(name, geom, at, rot, mat):
    """One catalog prop as a single mesh object: base on the floor at `at`, turned `rot` degrees (front faces -y at 0)."""
    verts, faces = geom
    me = bpy.data.meshes.new(name)
    me.from_pydata([tuple(v) for v in verts], [], [tuple(f) for f in faces])
    me.validate(clean_customdata=False)
    me.update()
    o = bpy.data.objects.new(name, me)
    bpy.context.scene.collection.objects.link(o)
    o.location = (float(at[0]), float(at[1]), float(at[2]) if len(at) > 2 else 0.0)
    o.rotation_euler = (0, 0, math.radians(rot))
    o.data.materials.append(mat)
    return o


def build_catalog_set(name, mat):
    spec = catalog.set_spec(name)
    for p in spec["pieces"]:
        t = p["type"]
        if t == "box":
            _box(p["name"], tuple(p["at"]), tuple(p["size"]), mat, rot_z=float(p.get("rot", 0)))
        else:
            _prop_mesh(p["name"], catalog.piece_geometry(p), p["at"], float(p.get("rot", 0)), mat)


# ---------------------------------------------------------------- recipe validation

def _figures():
    return json.load(open(os.path.join(os.path.dirname(__file__), "m2m", "figures.json")))["figures"]


def normalize(r):
    """Fill defaults and check a recipe. Raises RecipeError with a plain-English message."""
    if not isinstance(r, dict):
        raise RecipeError("recipe must be a JSON object")
    out = {}
    out["duration"] = float(r.get("duration", 8))
    if not 2 <= out["duration"] <= 15:
        raise RecipeError("duration must be 2 to 15 seconds (video models take 2-15 s reference videos)")
    out["fps"] = int(r.get("fps", 24))
    if out["fps"] not in (16, 24, 30):
        raise RecipeError("fps must be 16, 24 or 30 (H3 Lite needs 24+)")
    out["size"] = str(r.get("size", "720x1280"))
    if out["size"] not in SIZES:
        raise RecipeError(f"size must be one of {sorted(SIZES)}")
    out["far"] = float(r.get("far", 16))
    s = r.get("set", "empty")
    s = {"name": s} if isinstance(s, str) else dict(s)
    if s.get("name", "empty") not in SETS and not catalog.set_has(s.get("name", "")):
        saved = assets.get("sets", s.get("name"))      # a saved set: its base plus its own removes and adds
        if saved is None:
            near = [x["name"] for x in catalog.search_sets(str(s.get("name", "")).replace("_", " "), limit=5)]
            raise RecipeError(f"unknown set '{s.get('name')}'. Built-in sets: {', '.join(SETS)}; catalog sets like "
                              f"{', '.join(near) or 'living_room, cafe, city_street'} (search_sets); or a saved set")
        d = saved["data"]
        s = dict(s, name=d["base"], saved=saved["name"], remove=list(d.get("remove", [])) + list(s.get("remove", [])),
                 add=list(d.get("add", [])) + list(s.get("add", [])))
    s.setdefault("name", "empty")
    s["catalog"] = s["name"] not in SETS
    s["remove"] = list(s.get("remove", []))
    s["add"] = [dict(a) for a in s.get("add", [])]
    for a in s["add"]:
        t = a.get("type", "box")
        if t not in ("box", "cylinder") and not catalog.has(t):
            near = [x["name"] for x in catalog.search_props(str(t).replace("_", " "), limit=5)]
            raise RecipeError(f"set.add type '{t}' is not 'box', 'cylinder' or a catalog prop"
                              + (f" (did you mean {', '.join(near)}?)" if near else " (search_props finds props)"))
        if "at" not in a or not 2 <= len(a["at"]) <= 3:
            raise RecipeError("set.add items need 'at': [x, y, z] (box/cylinder: centre; catalog prop: [x, y] floor point, "
                              "optional z = height of its base, e.g. a table top)")
        if t not in ("box", "cylinder") and len(a["at"]) == 2:
            a["at"] = [float(a["at"][0]), float(a["at"][1]), 0.0]
        if t in ("box", "cylinder") and len(a["at"]) == 2:
            a["at"] = [float(a["at"][0]), float(a["at"][1]), float(a.get("size", [1, 1, 1])[2]) / 2 if t == "box" else float(a.get("h", 1.0)) / 2]
    out["set"] = s

    fx = []
    for i, e in enumerate(r.get("fx", [])):
        e = dict(e)
        if e.get("type") != "explosion":
            raise RecipeError("fx type must be 'explosion' (more effects later)")
        if "at" not in e:
            raise RecipeError("explosion needs 'at': [x, y]")
        e.setdefault("name", f"blast{i if i else ''}")
        e.setdefault("t", 0.5)
        e.setdefault("size", 1.0)
        e.setdefault("car", True)
        e.setdefault("shake", True)
        fx.append(e)
    out["fx"] = fx

    actors = []
    names = set()
    for i, a in enumerate(r.get("actors", [])):
        a = dict(a)
        if a.get("character"):                          # a saved character fills what the actor leaves out
            ch = assets.get("characters", a["character"])
            if ch is None:
                raise RecipeError(f"unknown character '{a['character']}' (save it in the library first)")
            d = ch["data"]
            a.setdefault("name", ch["name"])
            a.setdefault("height", d.get("height", 1.70))
            a.setdefault("look", d.get("look", ""))
            if d.get("figure"):
                a.setdefault("figure", d["figure"])
            if "props" not in a:
                a["props"] = [dict(p) if isinstance(p, dict) else p for p in d.get("props", [])]
        a.setdefault("name", f"actor{i + 1}")
        if a["name"] in names or a["name"] in ("group", "camera") or a["name"] in [e["name"] for e in fx]:
            raise RecipeError(f"actor name '{a['name']}' is taken or reserved")
        names.add(a["name"])
        a["height"] = float(a.get("height", 1.70))
        if a.get("figure"):                             # the body Studio draws and the guide videos render
            figs = _figures()
            if a["figure"] not in figs:
                raise RecipeError(f"unknown figure '{a['figure']}'. Figures: {', '.join(figs)}")
        a["mark"] = [float(v) for v in a.get("mark", [0, 0])]
        moves = a.get("moves") or [{"move": a.get("move", "confident_walk")}]
        mv = []
        for j, m in enumerate(moves):
            m = {"move": m} if isinstance(m, str) else dict(m)
            if not library.exists(m.get("move")):
                raise RecipeError(f"unknown move '{m.get('move')}'. Use search_moves to find one.")
            try:
                rig.expand(list(library.get(m["move"]).get("layers", [])) + list(m.get("layers", [])))
            except ValueError as e:
                raise RecipeError(f"{a['name']}: move {j + 1} ({m['move']}) layers: {e}")
            if "speed" in m and not 0.25 <= float(m["speed"]) <= 4:
                raise RecipeError(f"{a['name']}: move {j + 1} speed must be 0.25 to 4")
            m.setdefault("at", 0.0 if j == 0 else None)
            if m["at"] is None:
                raise RecipeError(f"{a['name']}: move {j + 1} needs 'at' (seconds into the shot)")
            m["at"] = float(m["at"])
            m.setdefault("turn", 0.6)
            m.setdefault("face", "camera" if j == 0 else None)
            mv.append(m)
        if mv[0]["at"] != 0:
            mv[0]["at"] = 0.0
        if any(mv[k]["at"] <= mv[k - 1]["at"] for k in range(1, len(mv))):
            raise RecipeError(f"{a['name']}: move times must increase")
        a["moves"] = mv
        props = []
        for k, pr in enumerate(a.get("props", [])):
            pr = {"type": pr} if isinstance(pr, str) else dict(pr)
            if pr.get("type") not in PROPS:
                sp = assets.get("props", pr.get("type"))   # a saved prop: built-in shape + its own size and look
                if sp is None:
                    raise RecipeError(f"{a['name']}: prop {k + 1} type must be one of {', '.join(PROPS)} or a saved prop")
                d = sp["data"]
                pr["saved"] = sp["name"]; pr["type"] = d["base"]
                pr.setdefault("look", d.get("look", ""))
                pr.setdefault("hand", d.get("hand", "r"))
                if d.get("size"):
                    pr.setdefault("size", d["size"])
            pr["hand"] = str(pr.get("hand", "r"))[:1]
            if pr["hand"] not in ("r", "l"):
                raise RecipeError(f"{a['name']}: prop hand must be 'r' or 'l'")
            pr["from"] = float(pr.get("from", 0)); pr["to"] = float(pr.get("to", out["duration"]))
            if pr["type"] == "box":
                sz = [float(v) for v in pr.get("size", [0.1, 0.1, 0.1])]
                if len(sz) != 3 or not all(0.01 <= v <= 1.5 for v in sz):
                    raise RecipeError(f"{a['name']}: box prop size must be [across, along, thick] in metres, 0.01-1.5 each")
                pr["size"] = sz
            props.append(pr)
        if len(props) > 4:
            raise RecipeError(f"{a['name']}: at most 4 props")
        a["props"] = props
        actors.append(a)
    out["actors"] = actors

    cam = dict(r.get("camera", {}))
    cam.setdefault("lens", 35)
    cam.setdefault("handheld", 0.004)
    if "preset" in cam:
        if cam["preset"] not in CAMERA_MOVES:
            raise RecipeError(f"camera.preset must be one of {', '.join(CAMERA_MOVES)}")
        cam.setdefault("target", actors[0]["name"] if actors else None)
    else:
        keys = cam.get("keys") or [{"t": 0, "pos": [0, -5.0, 1.5], "look": actors[0]["name"] if actors else [0, 0, 1.2]}]
        keys = sorted((dict(k) for k in keys), key=lambda k: float(k.get("t", 0)))
        if "pos" not in keys[0]:
            raise RecipeError("the first camera key needs 'pos': [x, y, z]")
        if "look" not in keys[0]:
            raise RecipeError("the first camera key needs 'look' (a point, an actor name, 'group' or an fx name)")
        cam["keys"] = keys
        if "follow" in cam:
            f = dict(cam["follow"])
            f.setdefault("target", "group")
            f.setdefault("distance", 4.5)
            f.setdefault("from", 0.0)
            f.setdefault("center", 0.6)
            cam["follow"] = f
    out["camera"] = cam
    out["room_t"] = r.get("room_t")
    out["guide_body"] = "mannequin" if r.get("guide_body") == "mannequin" else "figure"
    out["depth"] = "linear" if r.get("depth") == "linear" else "inverse"
    out["clay"] = r.get("clay", True) is not False
    for k, lo, hi, dv in (("clay_scale", 25, 100, 40), ("clay_samples", 1, 64, 6), ("depth_samples", 1, 16, 3), ("clay_step", 1, 4, 2)):
        try:
            out[k] = int(min(hi, max(lo, float(r.get(k, dv)))))
        except (TypeError, ValueError):
            raise RecipeError(f"{k} must be a number")
    return out


# ---------------------------------------------------------------- actors

class Actor:
    """A person: a chain of moves, cross-faded, each turned to face its target and anchored where the last ended."""

    def __init__(self, spec, resolve_face, fade=0.3):
        self.name, self.spec, self.fade = spec["name"], spec, fade
        self.segs = []
        self.rigs = []
        anchor = np.array([spec["mark"][0], 0.0, -spec["mark"][1]])    # maya coords
        prev_yaw = 0.0
        for j, m in enumerate(spec["moves"]):
            meta = library.get(m["move"])
            travel = m.get("travel", 1.0 if meta["travel"] else 0.25)
            dur = m.get("duration") or meta.get("duration")
            if meta.get("duration") and m.get("skip"):
                dur = max(0.3, dur - float(m["skip"]))
            clip = Clip(library.path(m["move"]), start=meta["start"] + float(m.get("skip", 0)),
                        duration=dur, height=spec["height"], travel=float(travel),
                        mirror=bool(m.get("mirror", False)))
            Rs = np.eye(3)
            if meta["travel"]:
                d = _hip(clip.points(min(clip.duration - 0.01, 2.5))[0]) - _hip(clip.points(0.0)[0])
                if math.hypot(d[0], d[2]) > 0.3:
                    Rs = _rot("Y", -math.degrees(math.atan2(d[0], d[2])))
            keys = rig.expand(list(meta.get("layers", [])) + list(m.get("layers", [])))
            rg = rig.Rig(keys, fix=meta.get("fix"))
            seg = dict(at=m["at"], turn=float(m["turn"]), c=clip, Rs=Rs, anchor=None, yaw=None,
                       speed=float(m.get("speed", meta.get("speed", 1.0))), loop=bool(m.get("loop", meta.get("loop", False))),
                       rig=rg if rg.active() else None, reverse=bool(m.get("reverse", meta.get("reverse", False))),
                       cycle=bool(meta.get("cycle", False)))
            if seg["cycle"]:        # a repeating cycle: wrap around and carry on from where it got to
                cd = _hip(clip.points(clip.duration - 0.01)[0]) - _hip(clip.points(0.0)[0])
                seg["cyc_d"] = np.array([cd[0], 0.0, cd[2]])
            if seg["reverse"]:      # the backward play starts at the clip's end: measure travel from there
                h0 = _hip(clip.points(clip.duration - 0.01)[0] @ Rs.T)
                seg["h0"] = np.array([h0[0], 0.0, h0[2]])
            self.rigs.append((m["move"], rg))
            if j > 0:
                anchor = self._seg_world(self.segs[-1], m["at"], yaw_override=self.segs[-1]["yaw"])[4]
            seg["anchor"] = np.array([anchor[0], 0.0, anchor[2]])
            face = m.get("face")
            if face is None:
                yaw = prev_yaw
            else:
                yaw = resolve_face(face, (seg["anchor"][0], -seg["anchor"][2]), m["at"])
            yaw = prev_yaw + ((yaw - prev_yaw + 180) % 360 - 180)        # turn the short way
            seg["yaw"] = yaw
            prev_yaw = yaw
            self.segs.append(seg)

    def _yaw(self, t):
        y = self.segs[0]["yaw"]
        for s in self.segs[1:]:
            if t <= s["at"] - s["turn"]:
                break
            w = _smooth((t - (s["at"] - s["turn"])) / max(1e-3, s["turn"]))
            y = y + (s["yaw"] - y) * w
            if w < 1:
                break
        return y

    def _seg_world(self, s, t, yaw_override=None):
        c = s["c"]
        lt = max(0.0, t - s["at"])
        tl, d = lt * s["speed"], c.duration - 0.01
        laps = 0
        if s["loop"] and tl > d:
            k, r = divmod(tl, d)
            if s.get("cycle"):
                tl, laps = r, int(k)                        # a real cycle: wrap, keep the distance covered
            else:
                tl = r if int(k) % 2 == 0 else d - r        # ping-pong, so there is no jump
        tl = min(tl, d)
        if s.get("reverse"):
            tl = d - tl                                     # played backwards: a walk becomes a backward walk
        body, hands, head_c, hR = c.points(tl)
        if laps:
            sh = laps * s["cyc_d"]
            body, hands, head_c = body + sh, hands + sh, head_c + sh
        if s["rig"] is not None:
            body, hands, head_c, hR = s["rig"].apply(lt, body, hands, head_c, hR)
        Rs = s["Rs"]
        body, hands, head_c, hR = body @ Rs.T, hands.reshape(-1, 3) @ Rs.T, head_c @ Rs.T, Rs @ hR
        hl = _hip(body); hl = np.array([hl[0], 0.0, hl[2]]) - s.get("h0", 0.0)
        Rp = _rot("Y", s["yaw"])
        hw = s["anchor"] + Rp @ hl
        R = _rot("Y", self._yaw(t) if yaw_override is None else yaw_override)
        hl = hl + s.get("h0", 0.0)
        f = lambda p: (p - hl) @ R.T + hw
        return f(body), f(hands).reshape(2, 21, 3), f(head_c), R @ hR, hw

    def points(self, t):
        segs, h = self.segs, self.fade / 2
        i = max(k for k, s in enumerate(segs) if s["at"] <= t or k == 0)
        pair = None
        if i + 1 < len(segs) and t >= segs[i + 1]["at"] - h:
            pair = (segs[i], segs[i + 1], _smooth((t - (segs[i + 1]["at"] - h)) / self.fade))
        elif i > 0 and t < segs[i]["at"] + h:
            pair = (segs[i - 1], segs[i], _smooth((t - (segs[i]["at"] - h)) / self.fade))
        if pair is None:
            return self._seg_world(segs[i], t)[:4]
        a, b, w = pair
        A, Bb = self._seg_world(a, t), self._seg_world(b, t)
        return (A[0] * (1 - w) + Bb[0] * w, A[1] * (1 - w) + Bb[1] * w, A[2] * (1 - w) + Bb[2] * w,
                Bb[3] if w > 0.5 else A[3])


# ---------------------------------------------------------------- effects

def build_explosion(mat, e, fps, n, prefix):
    """Car thrown up, a fireball plus two secondary blasts, a smoke column and ballistic debris."""
    cx, cy = e["at"][:2]
    k = float(e["size"])
    f0 = int(round(e["t"] * fps))
    objs = []
    if e.get("car", True):
        body = _box(prefix + "car_body", (cx, cy, 0.55), (1.8, 4.2, 0.75), mat)
        cabin = _box(prefix + "car_cabin", (cx, cy + 0.2, 1.2), (1.6, 2.2, 0.6), mat)
        for o, base_z in ((body, 0.55), (cabin, 1.2)):
            o.rotation_mode = "XYZ"
            for f in range(n):
                t = (f - f0) / fps
                if t <= 0:
                    z, rx, ry = base_z, 0, 0
                else:
                    hgt = max(0.0, 6.5 * t - 4.9 * t * t) * min(1.5, k)
                    z, rx, ry = base_z + hgt, min(t, 1.3) * 0.5, -min(t, 1.3) * 0.9
                o.location = (cx + (0.6 * min(t, 1.3) if t > 0 else 0), cy, z)
                o.rotation_euler = (rx, ry, 0)
                o.keyframe_insert("location", frame=f)
                o.keyframe_insert("rotation_euler", frame=f)
            objs.append(o)
    balls = [((cx, cy, 1.0), 1.5 * k, 0.0), ((cx - 0.8 * k, cy + 0.7 * k, 0.8), 1.05 * k, 0.12),
             ((cx + 0.7 * k, cy - 0.5 * k, 1.3), 0.9 * k, 0.22)]
    for i, ((x, y, z), rmax, dt) in enumerate(balls):
        bpy.ops.mesh.primitive_ico_sphere_add(subdivisions=2, radius=1, location=(x, y, z))
        s = bpy.context.active_object; s.name = f"{prefix}fireball_{i}"; s.data.materials.append(mat)
        for f in range(n):
            t = (f - f0) / fps - dt
            if t <= 0:
                r, zz = 0.001, z
            else:
                r = rmax * (1 - math.exp(-t / 0.18)) * (1 + 0.05 * t)
                zz = z + 0.45 * t + 0.4 * (1 - math.exp(-t / 0.3))
            s.scale = (r, r, r * 0.9)
            s.location = (x, y, zz)
            s.keyframe_insert("scale", frame=f)
            s.keyframe_insert("location", frame=f)
        objs.append(s)
    bpy.ops.mesh.primitive_cone_add(vertices=16, radius1=0.9 * k, radius2=1.8 * k, depth=1, location=(cx, cy, 2.0))
    smoke = bpy.context.active_object; smoke.name = prefix + "smoke"; smoke.data.materials.append(mat)
    for f in range(n):
        t = (f - f0) / fps - 0.35
        hgt = 0.001 if t <= 0 else min(7.0 * k, 2.4 * t + 1.0)
        smoke.scale = (1 if t > 0 else 0.001, 1 if t > 0 else 0.001, hgt)
        smoke.location = (cx, cy, 1.6 + hgt / 2)
        smoke.keyframe_insert("scale", frame=f)
        smoke.keyframe_insert("location", frame=f)
    objs.append(smoke)
    rng = np.random.default_rng(3)
    for i in range(16):
        size = rng.uniform(0.12, 0.35, 3)
        o = _box(f"{prefix}debris_{i}", (cx, cy, 1.0), tuple(size), mat)
        o.rotation_mode = "XYZ"
        ang = rng.uniform(0, 2 * math.pi)
        sp = rng.uniform(3, 8) * math.sqrt(k)
        vx, vy, vz = sp * math.cos(ang), sp * math.sin(ang), rng.uniform(4, 9)
        spin = rng.normal(0, 8, 3)
        for f in range(n):
            t = (f - f0) / fps
            if t <= 0:
                o.scale = (0.001, 0.001, 0.001); loc = (cx, cy, 1.0); rot = (0, 0, 0)
            else:
                o.scale = tuple(size)
                zz = max(size[2] / 2, 1.0 + vz * t - 4.9 * t * t)
                loc = (cx + vx * t, cy + vy * t, zz); rot = tuple(spin * t)
            o.location = loc; o.rotation_euler = rot
            for kk in ("location", "rotation_euler", "scale"):
                o.keyframe_insert(kk, frame=f)
        objs.append(o)
    return objs


# ---------------------------------------------------------------- shot

def _make_prop(name, pr, mat):
    spec = PROPS[pr["type"]]
    if spec["shape"] == "cyl":
        bpy.ops.mesh.primitive_cylinder_add(vertices=16, radius=1.0, depth=1.0)
    else:
        bpy.ops.mesh.primitive_cube_add(size=1)
    o = bpy.context.active_object
    o.name = name
    o.data.materials.append(mat)
    o.rotation_mode = "QUATERNION"
    return o


def _pose_prop(o, pr, hand, visible, frame):
    """Place a prop in a hand (21 hand points, maya axes) and keyframe it. Hidden (scale 0) outside its window."""
    from mathutils import Matrix
    spec = PROPS[pr["type"]]
    Wr, idx, mid, pky, mtip = (B(hand[i]) for i in (0, 5, 9, 17, 12))
    along = (mid - Wr).normalized()
    across = idx - pky
    across = (across - along * across.dot(along)).normalized()
    normal = along.cross(across)
    if normal.dot(mtip - mid) < 0:            # palm side = where the fingers curl to
        normal = -normal
    palm = (Wr + idx + mid + pky) / 4
    if spec["shape"] == "box":
        w, l, th = pr.get("size") or spec["size"]
        loc = palm + along * 0.02 + normal * (0.012 + th / 2)
        R = Matrix((across, along, across.cross(along))).transposed()
        scale = (w, l, th)
    elif spec["shape"] == "cyl":
        loc = palm + normal * (spec["r"] + 0.01)
        x = along; z = across; y = z.cross(x)
        R = Matrix((x, y, z)).transposed()
        scale = (spec["r"], spec["r"], spec["h"])
    else:   # hanging bag: top at the grip, hangs straight down, turned with the hand
        w, d, h = spec["size"]
        down = Vector((0, 0, -1))
        loc = palm + normal * 0.02 + down * (0.05 + h / 2)
        x = Vector((across.x, across.y, 0))
        x = x.normalized() if x.length > 1e-3 else Vector((1, 0, 0))
        R = Matrix((x, Vector((0, 0, 1)).cross(x), Vector((0, 0, 1)))).transposed()
        scale = (w, d, h)
    o.location = loc
    o.rotation_quaternion = R.to_quaternion()
    o.scale = scale if visible else (0, 0, 0)
    for k in ("location", "rotation_quaternion", "scale"):
        o.keyframe_insert(k, frame=frame)


class Shot:
    def __init__(self, recipe):
        self.r = r = normalize(recipe)
        self.fps, self.dur = r["fps"], r["duration"]
        self.n = int(round(self.dur * self.fps)) + 1
        self.W, self.H = (int(v) for v in r["size"].split("x"))
        self.fx = {e["name"]: e for e in r["fx"]}

    # --- camera key positions without follow (used to face "camera")
    def _key_pos(self, t):
        keys = [k for k in self.r["camera"].get("keys", []) if "pos" in k]
        if not keys:
            return np.array([0.0, -5.0, 1.5])
        if t <= keys[0].get("t", 0):
            return np.array(keys[0]["pos"], float)
        for a, b in zip(keys, keys[1:]):
            if a.get("t", 0) <= t <= b["t"]:
                w = _smooth((t - a.get("t", 0)) / max(1e-3, b["t"] - a.get("t", 0)))
                return np.array(a["pos"], float) * (1 - w) + np.array(b["pos"], float) * w
        return np.array(keys[-1]["pos"], float)

    def _resolve_face(self, face, src_xy, t):
        if isinstance(face, (int, float)):
            return float(face)
        if isinstance(face, (list, tuple)):
            return _yaw_to(src_xy, face)
        if face == "camera":
            if "preset" in self.r["camera"]:
                return 0.0
            p = self._key_pos(t)
            return _yaw_to(src_xy, p[:2])
        if face in self.fx:
            return _yaw_to(src_xy, self.fx[face]["at"][:2])
        for a in self.r["actors"]:
            if a["name"] == face:
                return _yaw_to(src_xy, a["mark"])
        raise RecipeError(f"face target '{face}' not found (use 'camera', an actor, an fx name, [x, y] or degrees)")

    def build(self):
        r, n, fps = self.r, self.n, self.fps
        _clear()
        sc = bpy.context.scene
        sc.render.engine = "CYCLES"; sc.cycles.device = "CPU"; sc.cycles.samples = 1; sc.cycles.use_denoising = False
        sc.render.resolution_x, sc.render.resolution_y = self.W, self.H
        sc.render.image_settings.file_format = "PNG"
        sc.view_settings.view_transform = "Standard"
        sc.frame_start, sc.frame_end = 0, n - 1
        world = bpy.data.worlds.new("w"); sc.world = world; world.color = (0, 0, 0)
        mat = _depth_material(1.5, r["far"])
        if r["set"].get("catalog"):
            build_catalog_set(r["set"]["name"], mat)
        else:
            build_set(r["set"]["name"], mat)
        removed = []
        for pat in r["set"]["remove"]:
            for o in list(bpy.data.objects):
                if o.name == pat or (pat.endswith("*") and o.name.startswith(pat[:-1])):
                    removed.append(o.name)
                    bpy.data.objects.remove(o, do_unlink=True)
        self.removed = removed
        for i, a in enumerate(r["set"]["add"]):
            nm = a.get("name", f"added_{i}")
            if a.get("type", "box") == "box":
                _box(nm, tuple(a["at"]), tuple(a.get("size", [1, 1, 1])), mat, rot_z=float(a.get("rot", 0)))
            elif a["type"] != "cylinder":
                _prop_mesh(nm, catalog.geometry(a["type"]), a["at"], float(a.get("rot", 0)), mat)
            else:
                _cyl(nm, tuple(a["at"]), float(a.get("r", 0.3)), float(a.get("h", 1.0)), mat, verts=16)
        self.set_objs = [o for o in bpy.data.objects if o.type == "MESH"]
        self.fx_objs = {}
        for e in r["fx"]:
            self.fx_objs[e["name"]] = build_explosion(mat, e, fps, n, f"fx_{e['name']}_")
        # actors
        self.actors = [Actor(a, self._resolve_face) for a in r["actors"]]
        self.parts = []
        for a in self.actors:
            before = set(bpy.data.objects.keys())
            parts = build_body(mat)
            for nm in set(bpy.data.objects.keys()) - before:
                bpy.data.objects[nm].name = f"actor_{a.name}_{nm}"
            self.parts.append(parts)
        self.props = []
        for a, spec in zip(self.actors, r["actors"]):
            for k, pr in enumerate(spec.get("props", [])):
                self.props.append((a.name, pr, _make_prop(f"actor_{a.name}_prop{k}_{pr['type']}", pr, mat)))
        self.frames = []
        for f in range(n):
            t = f / fps
            fr = []
            for a, pa in zip(self.actors, self.parts):
                body, hands, head_c, hR = a.points(t)
                pose_body(pa, body, hands, head_c, hR, f)
                fr.append((body, hands, head_c))
                for who, pr, o in self.props:
                    if who == a.name:
                        _pose_prop(o, pr, hands[0 if pr["hand"] == "r" else 1], pr["from"] <= t <= pr["to"], f)
            self.frames.append(fr)
        self.hips = {a.name: np.array([list(B(_hip(fr[k][0]))) for fr in self.frames])
                     for k, a in enumerate(self.actors)}
        self.cam = self._camera()
        return self

    # --- look targets
    def _target(self, look, f):
        t = f / self.fps
        if isinstance(look, (list, tuple)):
            v = [float(x) for x in look] + [1.2] * (3 - len(look))
            return np.array(v[:3])
        if look == "group":
            if not self.hips:
                return np.array([0, 0, 1.3])
            return np.mean([np.array(h[f]) for h in self.hips.values()], 0) + np.array([0, 0, 0.45])
        if look in self.hips:
            return np.array(self.hips[look][f]) + np.array([0, 0, 0.45])
        if look in self.fx:
            e = self.fx[look]
            return np.array([e["at"][0], e["at"][1], 1.6 * float(e["size"])])
        raise RecipeError(f"camera look target '{look}' not found")

    def look_weights(self, f):
        """Which named target the camera is mostly looking at on frame f: (name, weight)."""
        cam = self.r["camera"]
        if "preset" in cam:
            return cam.get("target"), 1.0
        t = f / self.fps
        keys = cam["keys"]
        cur, w = keys[0]["look"], 1.0
        for a, b in zip(keys, keys[1:]):
            if "look" not in b:
                continue
            if t >= b["t"]:
                cur = b["look"]
            elif t > a.get("t", 0):
                ww = _smooth((t - a.get("t", 0)) / max(1e-3, b["t"] - a.get("t", 0)))
                return (b["look"], ww) if ww >= 0.5 else (cur, 1 - ww)
        return cur, w

    def _camera(self):
        cam_r, n, fps = self.r["camera"], self.n, self.fps
        if "preset" in cam_r:
            tgt = cam_r.get("target")
            targets = None
            if tgt in self.hips:
                h = self.hips[tgt]; k = max(1, fps // 2)
                sm = np.array([h[max(0, i - k):i + k + 1].mean(0) for i in range(n)])
                targets = [(p[0], p[1]) for p in sm]
            return make_camera(cam_r["preset"], n, lens=float(cam_r["lens"]), handheld=float(cam_r["handheld"]),
                               targets=targets)
        cam_data = bpy.data.cameras.new("cam")
        cam_data.lens = float(cam_r["lens"]); cam_data.sensor_fit = "VERTICAL"; cam_data.sensor_height = 24
        cam = bpy.data.objects.new("cam", cam_data)
        bpy.context.scene.collection.objects.link(cam); bpy.context.scene.camera = cam
        keys = cam_r["keys"]
        look_keys = [k for k in keys if "look" in k]
        rng = np.random.default_rng(11)
        jit = np.cumsum(rng.normal(0, 1, (n, 3)), 0)
        jit = (jit - np.linspace(jit[0], jit[-1], n)) * float(cam_r["handheld"])
        kick = rng.normal(0, 1, (n, 3))
        P = np.zeros((n, 3)); L = np.zeros((n, 3))
        fol = cam_r.get("follow")
        dir0 = None
        for f in range(n):
            t = f / fps
            pos = self._key_pos(t)
            # look: blend from one key's target to the next across the gap between them
            look = self._target(look_keys[0]["look"], f)
            for a, b in zip(look_keys, look_keys[1:]):
                if t >= b["t"]:
                    look = self._target(b["look"], f)
                elif t > a.get("t", 0):
                    w = _smooth((t - a.get("t", 0)) / max(1e-3, b["t"] - a.get("t", 0)))
                    look = self._target(a["look"], f) * (1 - w) + self._target(b["look"], f) * w
                    break
                else:
                    break
            if fol and t >= float(fol["from"]):
                tg = self._target(fol["target"], f)
                if dir0 is None:
                    # the way the target moves over the next second (fallback: camera -> target)
                    f1 = min(n - 1, f + fps)
                    d = self._target(fol["target"], f1)[:2] - tg[:2]
                    if np.linalg.norm(d) < 0.3:
                        d = pos[:2] - tg[:2]
                    dir0 = d / max(1e-6, np.linalg.norm(d))
                # keep the camera `distance` ahead of the target along its direction of travel
                s_cam, s_tg = pos[:2] @ dir0, tg[:2] @ dir0
                lat = np.array([-dir0[1], dir0[0]])
                if s_cam - s_tg < float(fol["distance"]):
                    s_cam = s_tg + float(fol["distance"])
                w2 = float(fol["center"]) * _smooth((t - float(fol["from"])) / 1.2)
                l_cam = (pos[:2] @ lat) * (1 - w2) + (tg[:2] @ lat) * w2
                pos = np.array([*(dir0 * s_cam + lat * l_cam), pos[2]])
            shake = 0.0
            for e in self.r["fx"]:
                te = t - float(e["t"])
                if e.get("shake", True) and te >= 0:
                    shake += 0.07 * float(e["size"]) * math.exp(-te / 0.35)
            P[f] = pos + jit[f] + kick[f] * shake
            L[f] = look + kick[f] * shake * 2
        k = max(1, fps // 6)
        Ps = np.array([P[max(0, i - k):i + k + 1].mean(0) for i in range(n)])
        Ps += P - np.array([P[max(0, i - 1):i + 2].mean(0) for i in range(n)])
        for f in range(n):
            cam.location = Vector(Ps[f].tolist())
            cam.rotation_mode = "QUATERNION"
            cam.rotation_quaternion = (Vector(L[f].tolist()) - cam.location).to_track_quat("-Z", "Y")
            cam.keyframe_insert("location", frame=f)
            cam.keyframe_insert("rotation_quaternion", frame=f)
        return cam

    # ------------------------------------------------------------ checks
    def check(self, step=2):
        sc = bpy.context.scene
        cam, fps, n = self.cam, self.fps, self.n
        issues = {}

        def add(code, what, t):
            issues.setdefault((code, what), []).append(t)

        actor_names = [a.name for a in self.actors]
        bboxes = []
        for o in self.set_objs:
            if o.name not in bpy.data.objects:
                continue
            ws = [o.matrix_world @ Vector(c) for c in o.bound_box]
            lo = np.min([[v.x, v.y, v.z] for v in ws], 0); hi = np.max([[v.x, v.y, v.z] for v in ws], 0)
            bboxes.append((o.name, lo, hi))
        vis_frac = {a: np.zeros(n) for a in actor_names}
        for f in range(0, n, step):
            t = f / fps
            sc.frame_set(f)
            dg = bpy.context.evaluated_depsgraph_get()
            cp = cam.matrix_world.translation.copy()
            c = np.array(cp)
            for name, lo, hi in bboxes:
                if np.all(c > lo - 0.05) and np.all(c < hi + 0.05) and name not in ("floor", "road", "dojo_floor"):
                    add("CAMERA_INSIDE", name, t)
            fwd = cam.matrix_world.to_quaternion() @ Vector((0, 0, -1))
            hit, loc, _, _, ob, _ = sc.ray_cast(dg, cp, fwd, distance=0.6)
            if hit and ob is not None and not ob.name.startswith("actor_"):
                add("TOO_CLOSE", ob.name, t)
            focus, wgt = self.look_weights(f)
            focus_actors = actor_names if focus == "group" else ([focus] if focus in actor_names else [])
            for k, a in enumerate(self.actors):
                body = self.frames[f][k][0]
                inside = 0
                for p in body:
                    v = world_to_camera_view(sc, cam, B(p))
                    if v.z > 0.1 and 0 <= v.x <= 1 and 0 <= v.y <= 1:
                        inside += 1
                vis_frac[a.name][f] = inside / len(body)
                if a.name in focus_actors and wgt >= 0.9:
                    if inside / len(body) < 0.85:
                        add("OUT_OF_FRAME", a.name, t)
                    for jn in ("neck", "r_hip"):
                        tp = B(body[NAMES.index(jn)])
                        d = tp - cp
                        dist = d.length
                        hit, loc, _, _, ob, _ = sc.ray_cast(dg, cp, d.normalized(), distance=max(0.01, dist - 0.15))
                        if hit and ob is not None and not ob.name.startswith(f"actor_{a.name}_"):
                            add("HIDDEN", f"{a.name} behind {ob.name}", t)
                            break
            if focus in self.fx and wgt >= 0.9:
                e = self.fx[focus]
                tp = Vector((e["at"][0], e["at"][1], 1.2))
                d = tp - cp
                hit, loc, _, _, ob, _ = sc.ray_cast(dg, cp, d.normalized(), distance=max(0.01, d.length - 2.5))
                if hit and ob is not None and not ob.name.startswith(f"fx_{focus}_"):
                    add("HIDDEN", f"{focus} behind {ob.name}", t)
            for e in self.r["fx"]:
                te = t - float(e["t"])
                if te > 0.2:
                    ctr = Vector((e["at"][0], e["at"][1], 1.6))
                    dist = (ctr - cp).length
                    rr = 1.8 * float(e["size"])
                    vfov = 2 * math.atan(12 / float(self.r["camera"]["lens"]))
                    if dist > 0 and (2 * math.atan(rr / dist)) / vfov > 0.75:
                        add("FX_FILLS_FRAME", e["name"], t)
        # actors too close to each other, jumps
        for i in range(len(actor_names)):
            hi_ = self.hips[actor_names[i]]
            step_len = np.linalg.norm(np.diff(hi_[:, :2], axis=0), axis=1)
            for f in np.where(step_len > 9.0 / fps)[0]:
                add("JUMP", actor_names[i], f / fps)
            for j in range(i + 1, len(actor_names)):
                # people may touch (hug, slow dance, kiss, grapple: hips 0.2-0.35 m apart); only bodies passing
                # through each other count: the two spines (pelvis to neck) closer than 0.14 m
                for f in range(0, n, step):
                    if _spine_gap(self.frames[f][i][0], self.frames[f][j][0]) < 0.14:
                        add("OVERLAP", f"{actor_names[i]} and {actor_names[j]}", f / fps)
        # reveals: a look change to an actor who was already in frame before the move
        cam_r = self.r["camera"]
        if "keys" in cam_r:
            lk = [k for k in cam_r["keys"] if "look" in k]
            for a, b in zip(lk, lk[1:]):
                tgt = b["look"]
                who = actor_names if tgt == "group" else ([tgt] if tgt in actor_names else [])
                if who and a["look"] != tgt:
                    f0 = int(a.get("t", 0) * fps)
                    seen = [w for w in who if vis_frac[w][f0 - f0 % step] > 0.5]
                    if seen:
                        add("NO_REVEAL", f"{', '.join(seen)} already in frame at {a.get('t', 0):.1f} s, before the camera turns to {tgt}", a.get("t", 0))

        msgs = {
            "CAMERA_INSIDE": "camera is inside '{w}'",
            "TOO_CLOSE": "'{w}' is within 0.6 m of the lens (fills the frame)",
            "OUT_OF_FRAME": "{w} is not fully in frame while the camera looks at them",
            "HIDDEN": "{w}",
            "FX_FILLS_FRAME": "explosion '{w}' fills most of the frame (move it further away or make it smaller)",
            "OVERLAP": "{w} pass through each other (spines closer than 0.14 m; touching and hugging are fine)",
            "JUMP": "{w} jumps more than 9 m/s (bad move join)",
            "NO_REVEAL": "pan reveals nothing: {w}",
        }
        out = []
        for (code, w), ts in issues.items():
            ts = sorted(ts)
            spans, s0, prev = [], ts[0], ts[0]
            for x in ts[1:]:
                if x - prev > 0.25:
                    spans.append((s0, prev)); s0 = x
                prev = x
            spans.append((s0, prev))
            when = ", ".join(f"{a:.1f}-{b:.1f} s" if b - a > 0.05 else f"{a:.1f} s" for a, b in spans)
            out.append(dict(code=code, message=msgs[code].format(w=w), when=when))
        for a in self.actors:          # custom-motion limits (the rig warns while the frames are evaluated)
            for move, rg in a.rigs:
                for w in sorted(rg.warn):
                    out.append(dict(code="POSE_LIMIT", message=f"{a.name} ({move}): {w}", when="-"))
        order = ["CAMERA_INSIDE", "HIDDEN", "OUT_OF_FRAME", "TOO_CLOSE", "OVERLAP", "JUMP", "FX_FILLS_FRAME", "NO_REVEAL", "POSE_LIMIT"]
        out.sort(key=lambda x: order.index(x["code"]))
        summary = []
        for a in actor_names:
            h = self.hips[a]
            summary.append(f"{a}: starts at ({h[0][0]:.1f}, {h[0][1]:.1f}), ends at ({h[-1][0]:.1f}, {h[-1][1]:.1f}), "
                           f"in frame {100 * vis_frac[a][::step].mean():.0f}% of the time")
        cl = np.array(cam.matrix_world.translation)
        sc.frame_set(0); c0 = np.array(cam.matrix_world.translation)
        sc.frame_set(n - 1); c1 = np.array(cam.matrix_world.translation)
        summary.append(f"camera: ({c0[0]:.1f}, {c0[1]:.1f}, {c0[2]:.1f}) -> ({c1[0]:.1f}, {c1[1]:.1f}, {c1[2]:.1f})")
        if self.removed:
            summary.append("removed: " + ", ".join(self.removed))
        return dict(ok=not any(x["code"] in ("CAMERA_INSIDE", "HIDDEN", "OUT_OF_FRAME", "TOO_CLOSE", "OVERLAP", "JUMP")
                               for x in out),
                    frames=self.n, fps=self.fps, duration=self.dur, issues=out, summary=summary)

    # ------------------------------------------------------------ render
    def _room_frame(self):
        rt = self.r.get("room_t")
        if rt is not None:
            return min(self.n - 1, int(round(float(rt) * self.fps)))
        names = [a.name for a in self.actors]
        for f in range(self.n):
            tg, w = self.look_weights(f)
            if (tg in names or tg == "group") and w >= 0.99:
                return f
        return 0

    def _bodies(self):
        """Swap the cylinder mannequins for skinned people (Mesh2Motion figures) in the rendered guide."""
        self.bodies = []
        if self.r.get("guide_body", "figure") == "mannequin":
            return
        mat = bpy.data.materials.get("depth")
        for i, (a, spec) in enumerate(zip(self.actors, self.r["actors"])):
            try:
                bd = figbody.Body(figbody.figure_for(spec, i), spec["height"], f"actor_{a.name}_", mat)
            except Exception as e:      # a body that fails to load falls back to the mannequin
                self.removed.append(f"{a.name}: body ({str(e)[:80]})")
                continue
            for f in range(self.n):
                b_, h_, hc_ = self.frames[f][i]
                bd.pose(b_, h_, hc_, f, B)
            objs, torso, head, neck, hands = self.parts[i]
            for o in [v[0] for v in objs.values()] + torso + [head, neck] + hands:
                o.hide_render = True
            self.bodies.append(bd)

    def _clay(self, out, progress=None):
        """A lit grey-clay version of the guide (same camera): shape, light and contact for the AI, no colours."""
        sc = bpy.context.scene
        W, H, n, fps = self.W, self.H, self.n, self.fps
        clay = bpy.data.materials.new("clay"); clay.use_nodes = True
        bsdf = clay.node_tree.nodes.get("Principled BSDF")
        bsdf.inputs["Base Color"].default_value = (0.62, 0.62, 0.6, 1)
        bsdf.inputs["Roughness"].default_value = 0.75
        vl = sc.view_layers[0]; vl.material_override = clay
        w = sc.world; w.use_nodes = True
        bg = w.node_tree.nodes.get("Background")
        bg.inputs["Color"].default_value = (0.42, 0.45, 0.5, 1); bg.inputs["Strength"].default_value = 0.35
        sun = bpy.data.objects.new("clay_sun", bpy.data.lights.new("clay_sun", "SUN"))
        sun.data.energy = 3.2; sun.data.angle = 0.18
        sun.rotation_euler = (math.radians(50), math.radians(10), math.radians(35))
        sc.collection.objects.link(sun)
        samples, den = sc.cycles.samples, sc.cycles.use_denoising
        sc.cycles.samples = int(self.r.get("clay_samples", 8))
        pct = sc.render.resolution_percentage
        sc.render.resolution_percentage = int(self.r.get("clay_scale", 50))     # half size: about 4x faster, plenty for the AI
        try:
            sc.cycles.use_denoising = True; sc.cycles.denoiser = "OPENIMAGEDENOISE"
        except Exception:
            sc.cycles.use_denoising = False
        sc.view_settings.view_transform = "AgX"
        kd = os.path.join(out, "clay_frames"); shutil.rmtree(kd, ignore_errors=True); os.makedirs(kd)
        step = int(self.r.get("clay_step", 2))          # every 2nd frame (12 fps for a 24 fps shot): half the time
        fr = self._room_frame()
        sc.render.use_persistent_data = True            # keep the scene between frames (faster)
        for k, f in enumerate(list(range(0, n, step))):
            sc.frame_set(f)
            sc.render.filepath = os.path.join(kd, f"{k:04d}.png")
            bpy.ops.render.render(write_still=True)
            if progress and k % 6 == 0:
                progress(0.5 + 0.45 * f / n)
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", f"{fps}/{step}", "-i", os.path.join(kd, "%04d.png"),
                        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "17", "-r", str(fps),
                        os.path.join(out, "clay.mp4")], check=True)
        shutil.copy(os.path.join(kd, f"{min(fr // step, (n - 1) // step):04d}.png"), os.path.join(out, "first_clay.png"))
        shutil.rmtree(kd, ignore_errors=True)
        # the preview and contact sheet show the clay version (easier to read for people and for the prompt AI)
        hw, hh = (W // 2) // 2 * 2, (H // 2) // 2 * 2
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", os.path.join(out, "depth.mp4"), "-i", os.path.join(out, "clay.mp4"),
                        "-filter_complex", f"[0]scale={hw}:{hh}[a];[1]scale={hw}:{hh}[b];[a][b]hstack",
                        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "22", os.path.join(out, "preview.mp4")], check=True)
        step = max(1, n // 16)
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", os.path.join(out, "clay.mp4"),
                        "-vf", f"select='not(mod(n\\,{step}))',scale=180:-2,tile=8x2", "-frames:v", "1", "-q:v", "4",
                        os.path.join(out, "sheet.jpg")], check=True)
        sc.render.resolution_percentage = pct
        sc.render.use_persistent_data = False
        return sun, samples, den

    def _depth_range(self):
        """Inverse depth (like Depth Anything), scaled to this shot: the people get most of the grey levels,
        so faces, arms and clothes show relief instead of one flat white shape."""
        if self.r.get("depth", "inverse") != "inverse":
            return
        sc = bpy.context.scene
        cam = self.cam
        near = 1e9
        for f in range(0, self.n, max(1, self.n // 24)):
            sc.frame_set(f)
            cp = cam.matrix_world.translation
            for fr in self.frames[f]:
                for p in fr[0]:
                    near = min(near, (B(p) - cp).length)
        far = float(self.r["far"])
        near = max(0.3, min(near - 0.6, far * 0.5)) if near < 1e8 else 1.5
        m = bpy.data.materials.get("depth"); nt = m.node_tree
        cam_n = next(x for x in nt.nodes if x.type == "CAMERA")
        mr = next(x for x in nt.nodes if x.type == "MAP_RANGE")
        inv = nt.nodes.new("ShaderNodeMath"); inv.operation = "DIVIDE"; inv.inputs[0].default_value = 1.0
        nt.links.new(cam_n.outputs["View Z Depth"], inv.inputs[1])
        nt.links.new(inv.outputs[0], mr.inputs["Value"])
        mr.inputs["From Min"].default_value = 1.0 / far
        mr.inputs["From Max"].default_value = 1.0 / near
        mr.inputs["To Min"].default_value = 0.0
        mr.inputs["To Max"].default_value = 1.0
        self.depth_near = round(near, 2)

    def render(self, out, progress=None):
        sc = bpy.context.scene
        cam, W, H, n, fps = self.cam, self.W, self.H, self.n, self.fps
        os.makedirs(out, exist_ok=True)
        self._bodies()
        self._depth_range()
        sc.cycles.samples = int(self.r.get("depth_samples", 4))      # a few samples: smooth (anti-aliased) edges
        dd, pd, cd = (os.path.join(out, s) for s in ("depth_frames", "pose_frames", "combo_frames"))
        for d in (dd, pd, cd):
            shutil.rmtree(d, ignore_errors=True); os.makedirs(d)
        for f in range(n):
            sc.frame_set(f)
            sc.render.filepath = os.path.join(dd, f"{f:04d}.png")
            bpy.ops.render.render(write_still=True)
            img = Image.new("RGB", (W, H))
            camp = np.array([cam.matrix_world.translation.x, cam.matrix_world.translation.z, -cam.matrix_world.translation.y])
            for body, hands3d, head_c in self.frames[f]:
                def proj(pts):
                    o = []
                    for p in pts:
                        v = world_to_camera_view(sc, cam, B(p))
                        o.append((v.x * W, (1 - v.y) * H, v.z))
                    return np.array(o)
                bp = proj(body)
                vis = bp[:, 2] > 0.15
                to_cam = camp - head_c; to_cam /= np.linalg.norm(to_cam)
                for name in FACE:
                    j = NAMES.index(name)
                    v = body[j] - head_c; v /= np.linalg.norm(v)
                    vis[j] = vis[j] and float(v @ to_cam) > (-0.35 if name.endswith("ear") else 0.15)
                one = draw_pose(bp[:, :2], vis, (W, H))
                hp = [proj(h) for h in hands3d]
                draw_hands(one, [h[:, :2] for h in hp], [bool((h[:, 2] > 0.15).all()) for h in hp])
                img = ImageChops.lighter(img, one)
            img.save(os.path.join(pd, f"{f:04d}.png"))
            dep = Image.open(os.path.join(dd, f"{f:04d}.png")).convert("RGB")
            mask = img.convert("L").point(lambda v: 255 if v > 0 else 0)
            combo = dep.copy(); combo.paste(img, (0, 0), mask)
            combo.save(os.path.join(cd, f"{f:04d}.png"))
            if progress and f % 12 == 0:
                progress((0.5 if self.r.get("clay", True) else 1.0) * f / n)
        for name, d in (("depth", dd), ("pose", pd), ("combo", cd)):
            subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", str(fps), "-i", os.path.join(d, "%04d.png"),
                            "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "16", "-r", str(fps),
                            os.path.join(out, name + ".mp4")], check=True)
        hw, hh = (W // 2) // 2 * 2, (H // 2) // 2 * 2
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", os.path.join(out, "depth.mp4"), "-i", os.path.join(out, "combo.mp4"),
                        "-filter_complex", f"[0]scale={hw}:{hh}[a];[1]scale={hw}:{hh}[b];[a][b]hstack",
                        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "22", os.path.join(out, "preview.mp4")], check=True)
        step = max(1, n // 16)
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", os.path.join(out, "combo.mp4"),
                        "-vf", f"select='not(mod(n\\,{step}))',scale=180:-2,tile=8x2", "-frames:v", "1", "-q:v", "4",
                        os.path.join(out, "sheet.jpg")], check=True)
        fr = self._room_frame()
        shutil.copy(os.path.join(pd, f"{fr:04d}.png"), os.path.join(out, "room_pose.png"))
        files = ["preview.mp4", "depth.mp4", "pose.mp4", "combo.mp4", "sheet.jpg", "room.png", "room_pose.png"]
        if self.r.get("clay", True):
            self._clay(out, progress)
            files += ["clay.mp4", "first_clay.png"]
        for pa in self.parts:
            objs, torso, head, neck, hands = pa
            for o in [v[0] for v in objs.values()] + torso + [head, neck] + hands:
                o.hide_render = True
        for bd in self.bodies:
            bd.hide(True)
        sc.frame_set(fr)
        if self.r.get("clay", True):            # the empty room, lit: the layout for the start photo
            sc.render.filepath = os.path.join(out, "room_clay.png")
            bpy.ops.render.render(write_still=True)
            files.append("room_clay.png")
            sc.view_layers[0].material_override = None
            sc.view_settings.view_transform = "Standard"
            sc.cycles.samples = int(self.r.get("depth_samples", 4)); sc.cycles.use_denoising = False
            sc.world.use_nodes = False
            for o in [o for o in bpy.data.objects if o.name == "clay_sun"]:
                o.hide_render = True
        sc.render.filepath = os.path.join(out, "room.png")
        bpy.ops.render.render(write_still=True)
        for d in (dd, pd, cd):
            shutil.rmtree(d, ignore_errors=True)
        return dict(room_frame_s=round(fr / fps, 2), bodies=[b.figure for b in self.bodies], files=files)


def _spine_gap(a, b):
    """Closest distance between two people's spines (pelvis centre to neck), sampled."""
    ia, ib, inn = NAMES.index("r_hip"), NAMES.index("l_hip"), NAMES.index("neck")
    u = np.linspace(0, 1, 7)[:, None]
    pa, pb = (a[ia] + a[ib]) / 2, (b[ia] + b[ib]) / 2
    sa = pa + u * (a[inn] - pa)
    sb = pb + u * (b[inn] - pb)
    return float(np.min(np.linalg.norm(sa[:, None] - sb[None], axis=2)))


def _fmt(t):
    return f"{t:.1f}".rstrip("0").rstrip(".")


def describe(shot):
    """A video-model prompt written from the recipe and the camera path: lens, camera move, each person's actions
    with times, and props. For H3 Lite style reference-to-video (start photo + depth guide)."""
    r, sc, cam, n, fps = shot.r, bpy.context.scene, shot.cam, shot.n, shot.fps
    lens = cam.data.lens
    pos, fwd = [], []
    for f in range(0, n, max(1, fps // 4)):
        sc.frame_set(f)
        pos.append(np.array(cam.matrix_world.translation))
        v = cam.matrix_world.to_quaternion() @ Vector((0, 0, -1))
        fwd.append(np.array(v))
    sc.frame_set(0)
    pos, fwd = np.array(pos), np.array(fwd)
    yaw = np.degrees(np.unwrap(np.arctan2(fwd[:, 1], fwd[:, 0])))
    pan = yaw[-1] - yaw[0]
    d = pos[-1] - pos[0]
    along = float(d[:2] @ fwd[0][:2] / max(1e-6, np.linalg.norm(fwd[0][:2])))
    f0 = fwd[0][:2]
    side = float((f0[0] * d[1] - f0[1] * d[0]) / max(1e-6, np.linalg.norm(f0)))
    rise = float(d[2])
    bits = []
    # distance to the nearest person matters more than world travel (a camera following her backward still closes in)
    fr = list(range(0, n, max(1, fps // 4)))
    near = lambda k: min((float(np.linalg.norm(pos[k][:2] - h[fr[k]][:2])) for h in shot.hips.values()), default=None)
    d0, d1 = near(0), near(len(fr) - 1)
    closer = (d0 - d1) if d0 is not None else 0.0
    if abs(closer) > 0.3:
        bits.append(("pushes in closer to the people" if closer > 0 else "pulls back from the people") + f" (about {abs(closer):.1f} m)")
        if abs(along) > 0.3 and (along > 0) != (closer > 0):
            bits.append(f"while travelling {'forward' if along > 0 else 'backward'} {abs(along):.1f} m with them")
    elif abs(along) > 0.3:
        bits.append(("slow push-in" if along > 0 else "slow pull-back") + f" of about {abs(along):.1f} m" + (", keeping the same distance to the people" if d0 is not None else ""))
    if abs(side) > 0.4:
        bits.append(f"trucks {abs(side):.1f} m to the {'left' if side > 0 else 'right'}")
    if abs(pan) > 12:
        bits.append(f"pans {abs(pan):.0f} degrees to the {'left' if pan > 0 else 'right'}")
    if abs(rise) > 0.25:
        bits.append(f"{'rises' if rise > 0 else 'lowers'} {abs(rise):.1f} m")
    move = ", ".join(bits) if bits else "holds steady (small handheld drift)"
    kind = "wide lens" if lens < 28 else "normal lens" if lens < 45 else "portrait lens"
    lines = [f"Camera: {kind} ({lens:.0f} mm), {move} over {_fmt(shot.dur)} seconds."]
    for spec in r["actors"]:
        acts = []
        mv = spec["moves"]
        for j, m in enumerate(mv):
            end = mv[j + 1]["at"] if j + 1 < len(mv) else shot.dur
            meta = library.get(m["move"]) or {}
            what = (meta.get("desc") or m["move"].replace("_", " ")).split(" (")[0].rstrip(".")
            if m.get("reverse", meta.get("reverse")):
                what += ", played backwards (moving backward)"
            if m.get("layers"):
                ev, last = [], None
                for k in m["layers"]:
                    t0 = float(k.get("t", 0)) + m["at"]
                    if "gesture" in k:
                        ev.append((t0, rig.GESTURES[k["gesture"]]["desc"].split(" (")[0].lower() + f" at {_fmt(t0)} s"))
                    elif "pose" in k and k["pose"] in rig.POSES:
                        if k["pose"] != last:
                            ev.append((t0, rig.POSES[k["pose"]]["desc"].lower() + f" from {_fmt(t0)} s"))
                        last = k["pose"]
                if ev:
                    what += "; then " + "; then ".join(x for _, x in sorted(ev))
            acts.append(f"{_fmt(m['at'])}-{_fmt(end)} s: {what}")
        props = [f"{p.get('look') or PROPS[p['type']]['desc'].split(' held')[0].split(' gripped')[0].split(' hanging')[0]} in the {'right' if p['hand'] == 'r' else 'left'} hand"
                 for p in spec.get("props", [])]
        who = spec["name"].capitalize() + (f" ({spec['look'].strip().rstrip('.')})" if spec.get("look", "").strip() else "")
        lines.append(f"{who}: " + "; ".join(acts) + (". Holding: " + ", ".join(props) if props else "") + ".")
    if r["fx"]:
        lines.append("Effects: " + "; ".join(f"a movie-style {e['type']} (special effect, nobody hurt) at {_fmt(e['t'])} s" for e in r["fx"]) + ".")
    head = ("Follow the camera move and body motion of the reference video exactly. The reference video is a grey "
            "layout guide only; render a real, photorealistic video that starts from the start photo.")
    return head + " " + " ".join(lines)


def _mesh(o):
    me = o.data
    v = [round(c, 3) for p in me.vertices for c in p.co]
    tris = []
    for poly in me.polygons:
        vs = list(poly.vertices)
        for k in range(1, len(vs) - 1):
            tris += [vs[0], vs[k], vs[k + 1]]
    return v, tris


def _xform(o):
    q = o.matrix_world.to_quaternion(); l = o.matrix_world.translation; sc = o.matrix_world.to_scale()
    return [round(l.x, 3), round(l.y, 3), round(l.z, 3), round(q.w, 4), round(q.x, 4), round(q.y, 4), round(q.z, 4),
            round(sc.x, 4), round(sc.y, 4), round(sc.z, 4)]


def export_data(shot):
    """Everything a browser needs to draw the shot: set meshes, animated fx/prop transforms, every actor's joints
    per frame, and the camera per frame. Blender axes (x right, y away, z up), metres."""
    sc = bpy.context.scene
    n, fps = shot.n, shot.fps
    static, anim = [], []
    actor_parts = set()
    for pa in shot.parts:
        objs, torso, head, neck, hand_objs = pa
        actor_parts |= {o.name for o, _ in objs.values()} | {torso[0].name, torso[1].name, head.name}
    for o in bpy.data.objects:
        if o.type != "MESH" or o.name in actor_parts or o.name.startswith("actor_") and "_prop" not in o.name:
            continue
        v, tris = _mesh(o)
        if len(v) > 30000:
            continue
        moving = o.animation_data is not None and o.animation_data.action is not None
        (anim if moving else static).append(dict(name=o.name, v=v, t=tris, **({} if moving else {"x": _xform(o)})))
    cam_frames = []
    for f in range(n):
        sc.frame_set(f)
        for a in anim:
            a.setdefault("x", []).append(_xform(bpy.data.objects[a["name"]]))
        m = shot.cam.matrix_world; q = m.to_quaternion(); l = m.translation
        cam_frames.append([round(l.x, 3), round(l.y, 3), round(l.z, 3), round(q.w, 4), round(q.x, 4), round(q.y, 4), round(q.z, 4)])
    sc.frame_set(0)
    actors = []
    for k, a in enumerate(shot.actors):
        fr = []
        for frame in shot.frames:
            body, hands, head_c = frame[k]
            pts = ([B(p) for p in body[:18]] + [B(p) for p in np.asarray(hands).reshape(-1, 3)] + [B(head_c)]
                   + [B(p) for p in body[18:]])         # 18 body, 42 hand, head centre (60), then heels/toes/waist/chest
            fr.append([round(c, 3) for p in pts for c in p])
        actors.append(dict(name=a.name, frames=fr))
    for a, spec in zip(actors, shot.r["actors"]):
        a.update(figure=spec.get("figure"), height=spec["height"])
    keys = []
    for spec in shot.r["actors"]:
        for j, m in enumerate(spec["moves"]):
            keys.append(dict(actor=spec["name"], t=m["at"], what=m["move"], kind="move", index=j))
            for k in m.get("layers", []):
                keys.append(dict(actor=spec["name"], t=round(m["at"] + float(k.get("t", 0)), 3), kind="layer", index=j,
                                 what=k.get("gesture") or k.get("pose") or "+".join(c for c in k if c not in ("t", "w"))))
    joints = NAMES + [f"hand_{h}{k}" for h in "rl" for k in range(21)] + ["head_c"] + XNAMES
    return dict(fps=fps, frames=n, duration=shot.dur, size=[shot.W, shot.H], joints=joints, hand_points=21,
                lens=round(shot.cam.data.lens, 2), sensor_height=24, static=static, animated=anim,
                camera=cam_frames, actors=actors, keys=keys)


def run(recipe, out, mode="plan", progress=None):
    """mode plan: build + checks (seconds). mode render: build + checks + all guide files.
    mode data: build + checks + scene.json for the browser studio."""
    shot = Shot(recipe).build()
    report = shot.check()
    try:
        report["video_prompt"] = describe(shot)
    except Exception as e:      # the prompt is a helper; never fail a plan because of it
        report["video_prompt_error"] = str(e)[:200]
    if mode == "render":
        report.update(shot.render(out, progress=progress))
    if mode == "data":
        os.makedirs(out, exist_ok=True)
        json.dump(dict(export_data(shot), report=report), open(os.path.join(out, "scene.json"), "w"), separators=(",", ":"))
    os.makedirs(out, exist_ok=True)
    json.dump(report, open(os.path.join(out, "report.json"), "w"), indent=1)
    return report
