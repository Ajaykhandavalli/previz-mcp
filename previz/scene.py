"""Low-poly Blender set + mocap mannequin -> guide videos for Wan.

Run with the Blender Python module (pip install bpy):
    python -m maya_pose.scene --bvh 81_18.bvh --start 0.6 --dur 5.4 --set bedroom --out DIR

Writes, from the same moving camera:
    depth.mp4   white = near, black = far (scene + body), for Wan 2.2 Fun Control
    pose.mp4    DWPose body + hands, for Wan Animate / Fun Control pose mode
    combo.mp4   depth with the pose drawn on top (handy for checking alignment)
    first_depth.png / first_pose.png   frame 0, for making a matching start photo
"""
import argparse
import math
import os
import shutil
import subprocess

import bpy
import numpy as np
from mathutils import Vector, Matrix
from bpy_extras.object_utils import world_to_camera_view
from PIL import Image

from .bvh import Clip, NAMES, ALL, FACE
from .draw import draw_pose, draw_hands


def B(p):
    """maya_pose world (x right, y up, z to camera) -> Blender (x right, y away, z up)."""
    return Vector((float(p[0]), float(-p[2]), float(p[1])))


# ---------------------------------------------------------------- scene

def _clear():
    bpy.ops.wm.read_factory_settings(use_empty=True)


def _depth_material(near, far):
    m = bpy.data.materials.new("depth")
    m.use_nodes = True
    nt = m.node_tree
    for n in list(nt.nodes):
        nt.nodes.remove(n)
    cam = nt.nodes.new("ShaderNodeCameraData")
    mr = nt.nodes.new("ShaderNodeMapRange")
    mr.inputs["From Min"].default_value = near
    mr.inputs["From Max"].default_value = far
    mr.inputs["To Min"].default_value = 1.0
    mr.inputs["To Max"].default_value = 0.0
    mr.clamp = True
    em = nt.nodes.new("ShaderNodeEmission")
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    nt.links.new(cam.outputs["View Z Depth"], mr.inputs["Value"])
    nt.links.new(mr.outputs["Result"], em.inputs["Color"])
    nt.links.new(em.outputs["Emission"], out.inputs["Surface"])
    return m


def _box(name, loc, size, mat, rot_z=0.0):
    bpy.ops.mesh.primitive_cube_add(size=1, location=loc, rotation=(0, 0, math.radians(rot_z)))
    o = bpy.context.active_object
    o.name = name
    o.scale = size
    o.data.materials.append(mat)
    return o


def _cyl(name, loc, r, h, mat, verts=8, r2=None):
    if r2 is None:
        bpy.ops.mesh.primitive_cylinder_add(vertices=verts, radius=r, depth=h, location=loc)
    else:
        bpy.ops.mesh.primitive_cone_add(vertices=verts, radius1=r, radius2=r2, depth=h, location=loc)
    o = bpy.context.active_object
    o.name = name
    o.data.materials.append(mat)
    return o


def build_set(kind, mat):
    """Simple low-poly sets around the origin. She stands at (0,0), facing -y (the camera)."""
    if kind == "empty":
        _box("floor", (0, 0, -0.01), (60, 60, 0.02), mat)
        return
    if kind != "milan":
        _box("floor", (0, 1.0, -0.01), (8, 8, 0.02), mat)
    if kind == "bedroom":
        _box("back_wall", (0, 2.2, 1.4), (6, 0.1, 2.8), mat)
        _box("side_wall", (-2.4, 0.5, 1.4), (0.1, 5, 2.8), mat)
        # window in the back wall: frame + sill
        _box("win_top", (1.3, 2.12, 2.15), (1.3, 0.08, 0.06), mat)
        _box("win_bot", (1.3, 2.12, 1.0), (1.3, 0.12, 0.06), mat)
        _box("win_l", (0.68, 2.12, 1.57), (0.06, 0.08, 1.2), mat)
        _box("win_r", (1.92, 2.12, 1.57), (0.06, 0.08, 1.2), mat)
        _box("win_mid", (1.3, 2.12, 1.57), (0.04, 0.06, 1.2), mat)
        # bed against the back wall, left
        _box("bed", (-1.2, 1.2, 0.25), (1.5, 2.0, 0.5), mat)
        _box("headboard", (-1.2, 2.1, 0.7), (1.6, 0.1, 1.0), mat)
        _box("pillow", (-1.2, 1.85, 0.57), (1.0, 0.35, 0.14), mat)
        # nightstand + lamp, right
        _box("nightstand", (0.6, 1.9, 0.27), (0.45, 0.4, 0.54), mat)
        _cyl("lamp_base", (0.6, 1.9, 0.62), 0.07, 0.16, mat)
        _cyl("lamp_shade", (0.6, 1.9, 0.82), 0.17, 0.24, mat, verts=10, r2=0.11)
        # standing mirror leaning on the side wall, a rug
        _box("mirror", (-2.25, -0.2, 0.9), (0.06, 0.6, 1.7), mat, rot_z=0)
        _box("rug", (0, 0.4, 0.005), (1.8, 1.2, 0.01), mat)
        _cyl("plant_pot", (2.0, 1.6, 0.2), 0.16, 0.4, mat, verts=10, r2=0.12)
        _cyl("plant", (2.0, 1.6, 0.75), 0.3, 0.7, mat, verts=7, r2=0.05)
    elif kind == "studio":
        _box("cyclorama", (0, 2.5, 2.0), (6, 0.1, 4.0), mat)
        _box("light_l", (-1.8, 0.3, 1.6), (0.5, 0.05, 0.7), mat, rot_z=-40)
        _cyl("stand_l", (-1.8, 0.3, 0.6), 0.02, 1.2, mat)
        _box("light_r", (1.8, 0.3, 1.6), (0.5, 0.05, 0.7), mat, rot_z=40)
        _cyl("stand_r", (1.8, 0.3, 0.6), 0.02, 1.2, mat)
        _box("apple_box", (0.9, 0.9, 0.15), (0.5, 0.3, 0.3), mat)
    elif kind == "milan":
        # a long Milan street: she walks from y=0 toward the camera (-y). Built from y=-14 to +8.
        _box("floor", (0, -3.0, -0.01), (14, 26, 0.02), mat)
        _box("road", (2.9, -3.0, -0.06), (2.6, 26, 0.02), mat)
        _box("curb_r", (1.55, -3.0, 0.07), (0.14, 26, 0.14), mat)
        # left: continuous facades with recessed doors/shop windows and an arcade of columns
        for i, y in enumerate(range(-13, 9, 4)):
            _box(f"facade_{i}", (-3.0, y, 3.5), (1.2, 3.9, 7.0), mat)
            _box(f"shop_{i}", (-2.36, y, 1.2), (0.06, 2.2, 2.0), mat)
            _box(f"sign_{i}", (-2.3, y, 2.5), (0.1, 1.8, 0.35), mat)
            _cyl(f"col_{i}", (-1.75, y + 1.9, 1.6), 0.13, 3.2, mat, verts=10)
        _box("arcade_roof", (-2.0, -3.0, 3.3), (1.6, 26, 0.25), mat)
        # right: cafe tables with umbrellas on the sidewalk, lamp posts, a parked scooter
        for i, y in enumerate((-9.0, -6.2, -3.4, 4.6)):
            _cyl(f"table_{i}", (1.05, y, 0.38), 0.32, 0.04, mat, verts=12)
            _cyl(f"tleg_{i}", (0.95, y, 0.19), 0.03, 0.38, mat)
            _box(f"chair_a{i}", (0.95, y - 0.55, 0.24), (0.38, 0.38, 0.48), mat)
            _box(f"chair_b{i}", (0.95, y + 0.55, 0.24), (0.38, 0.38, 0.48), mat)
            _cyl(f"umb_pole_{i}", (0.95, y, 1.2), 0.02, 2.0, mat)
            _cyl(f"umb_{i}", (0.95, y, 2.2), 1.0, 0.3, mat, verts=8, r2=0.05)
        for i, y in enumerate((-11.5, -4.8, 1.0, 6.5)):
            _cyl(f"lamp_{i}", (1.4, y, 2.0), 0.05, 4.0, mat)
            _box(f"lamp_head_{i}", (1.2, y, 4.0), (0.5, 0.18, 0.12), mat)
        _box("scooter", (2.0, -1.4, 0.45), (0.35, 1.5, 0.6), mat)
        # buildings across the road
        for i, y in enumerate(range(-13, 9, 5)):
            _box(f"far_facade_{i}", (6.2, y, 4.5 + (i % 2)), (1.2, 4.6, 9.0 + 2 * (i % 2)), mat)
            _box(f"balcony_{i}", (5.5, y, 3.2), (0.25, 2.0, 0.12), mat)
        _box("tram_wire", (2.9, -3.0, 5.2), (0.03, 26, 0.03), mat)
        # far end: buildings closing the street
        _box("end_l", (-1.0, 9.0, 4.0), (6, 1, 8), mat)
        _box("end_r", (4.5, 10.5, 5.0), (4, 1, 10), mat)
    elif kind == "dojo":   # karate hall: wood floor, shoji windows, banners, punching bags, beams
        _box("dojo_floor", (0, -1.0, -0.012), (10, 16, 0.02), mat)
        _box("back_wall", (0, 4.2, 2.0), (10, 0.15, 4.0), mat)
        _box("left_wall", (-4.6, -1.0, 2.0), (0.15, 16, 4.0), mat)
        _box("right_wall", (4.6, -1.0, 2.0), (0.15, 16, 4.0), mat)
        for i, y in enumerate((-6.0, -3.0, 0.0, 3.0)):           # tall window frames on the left wall
            _box(f"win_{i}", (-4.5, y, 1.9), (0.06, 1.8, 2.2), mat)
            _box(f"win_bar_{i}", (-4.45, y, 1.9), (0.04, 0.05, 2.2), mat)
        _box("shomen", (0, 4.08, 2.3), (2.4, 0.08, 1.4), mat)        # front shrine board on the back wall
        for i, x in enumerate((-2.6, 2.6)):                          # hanging banners
            _box(f"banner_{i}", (x, 4.08, 2.2), (0.7, 0.05, 2.0), mat)
        _box("weapon_rack", (-3.0, 4.0, 0.9), (1.6, 0.25, 1.4), mat)
        for i, y in enumerate((-4.0, -1.0, 2.0)):                    # heavy bags on the right
            _cyl(f"bag_{i}", (3.6, y, 1.2), 0.2, 1.1, mat, verts=14)
            _cyl(f"bag_rope_{i}", (3.6, y, 2.6), 0.015, 1.7, mat)
        for i, y in enumerate((-7.0, -4.0, -1.0, 2.0)):              # ceiling beams
            _box(f"beam_{i}", (0, y, 3.6), (10, 0.25, 0.3), mat)
        _box("bench", (-3.9, -2.5, 0.22), (0.45, 3.0, 0.08), mat)
    else:  # street: sidewalk, building fronts, lamp post
        _box("building_l", (-2.5, 3.0, 3.0), (3.0, 1.0, 6.0), mat)
        _box("building_r", (2.6, 4.0, 3.0), (3.0, 1.0, 6.0), mat)
        _box("door", (-1.6, 2.48, 1.1), (0.9, 0.06, 2.2), mat)
        _box("curb", (2.2, 0.0, 0.07), (0.15, 12, 0.14), mat)
        _cyl("lamp_post", (1.9, 1.5, 1.8), 0.05, 3.6, mat)
        _box("bench", (-1.4, 1.6, 0.25), (1.4, 0.45, 0.08), mat)


# ---------------------------------------------------------------- mannequin

BONES = [("r_shoulder", "r_elbow", 0.042), ("r_elbow", "r_wrist", 0.032),
         ("l_shoulder", "l_elbow", 0.042), ("l_elbow", "l_wrist", 0.032),
         ("r_hip", "r_knee", 0.068), ("r_knee", "r_ankle", 0.046),
         ("l_hip", "l_knee", 0.068), ("l_knee", "l_ankle", 0.046),
         ("r_ankle", "r_heel", 0.036), ("r_heel", "r_toe", 0.040), ("r_ankle", "r_toe", 0.032),
         ("l_ankle", "l_heel", 0.036), ("l_heel", "l_toe", 0.040), ("l_ankle", "l_toe", 0.032)]


def _segment(o, a, b, r):
    a, b = Vector(a), Vector(b)
    d = b - a
    o.location = (a + b) / 2
    o.rotation_mode = "QUATERNION"
    o.rotation_quaternion = Vector((0, 0, 1)).rotation_difference(d.normalized() if d.length > 1e-6 else Vector((0, 0, 1)))
    o.scale = (r, r, max(d.length, 1e-3))


def build_body(mat):
    objs = {}
    for a, b, r in BONES:
        bpy.ops.mesh.primitive_cylinder_add(vertices=10, radius=1, depth=1)
        o = bpy.context.active_object
        o.name = f"{a}-{b}"; o.data.materials.append(mat)
        objs[(a, b)] = (o, r)
    torso = []
    for nm, r1, r2 in (("pelvis", 1.0, 0.72), ("chest", 0.72, 1.0)):
        bpy.ops.mesh.primitive_cone_add(vertices=14, radius1=r1, radius2=r2, depth=1)
        o = bpy.context.active_object; o.name = nm; o.data.materials.append(mat)
        torso.append(o)
    bpy.ops.mesh.primitive_uv_sphere_add(segments=12, ring_count=8, radius=1)
    head = bpy.context.active_object; head.name = "head"; head.data.materials.append(mat)
    bpy.ops.mesh.primitive_cylinder_add(vertices=8, radius=1, depth=1)
    neck = bpy.context.active_object; neck.name = "neck"; neck.data.materials.append(mat)
    hands = []
    for side in "rl":
        bpy.ops.mesh.primitive_cube_add(size=1)
        h = bpy.context.active_object; h.name = side + "_hand"; h.data.materials.append(mat)
        hands.append(h)
    return objs, torso, head, neck, hands


def pose_body(parts, body, hands3d, head_c, hR, frame):
    objs, torso, head, neck, hand_objs = parts
    P = {n: B(body[i]) for i, n in enumerate(ALL[:len(body)])}
    for (a, b), (o, r) in objs.items():
        if a not in P or b not in P:
            continue
        _segment(o, P[a], P[b], r)
        o.keyframe_insert("location", frame=frame)
        o.keyframe_insert("rotation_quaternion", frame=frame)
        o.keyframe_insert("scale", frame=frame)
    from mathutils import Matrix
    sh = (P["r_shoulder"] + P["l_shoulder"]) / 2
    hp = (P["r_hip"] + P["l_hip"]) / 2
    up = sh - hp
    z = up.normalized()
    across = (P["l_shoulder"] - P["r_shoulder"]).normalized()
    x = (across - z * across.dot(z)).normalized()
    y = z.cross(x)
    q = Matrix((x, y, z)).transposed().to_quaternion()
    half_sh = (P["r_shoulder"] - P["l_shoulder"]).length / 2
    waist = P.get("waist", hp + up * 0.42)
    top = sh - z * 0.03
    bottom = hp - z * 0.07

    def frame_q(a0, a1, side):      # each half of the torso follows its own part of the spine (bends at the waist)
        zz = (a1 - a0).normalized()
        xx = (side - zz * side.dot(zz)).normalized()
        return Matrix((xx, zz.cross(xx), zz)).transposed().to_quaternion()
    hip_side = (P["l_hip"] - P["r_hip"]).normalized()
    for o, a0, a1, rw, side in ((torso[0], bottom, waist, 0.16, hip_side), (torso[1], waist, top, half_sh * 0.92, across)):
        o.rotation_mode = "QUATERNION"
        o.location = (a0 + a1) / 2
        o.rotation_quaternion = frame_q(a0, a1, side)
        o.scale = (rw, rw * 0.62, (a1 - a0).length)
        for k in ("location", "rotation_quaternion", "scale"):
            o.keyframe_insert(k, frame=frame)
    hc = B(head_c)
    head.location = hc
    head.scale = (0.08, 0.095, 0.115)
    head.rotation_mode = "QUATERNION"
    Rb = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]]) @ hR @ np.array([[1, 0, 0], [0, 0, 1], [0, -1, 0]])
    head.rotation_quaternion = Matrix(Rb.tolist()).to_quaternion()
    head.keyframe_insert("location", frame=frame)
    head.keyframe_insert("rotation_quaternion", frame=frame)
    head.keyframe_insert("scale", frame=frame)
    _segment(neck, P["neck"], hc - (hc - P["neck"]) * 0.45, 0.045)
    for k in ("location", "rotation_quaternion", "scale"):
        neck.keyframe_insert(k, frame=frame)
    for h3, ho in zip(hands3d, hand_objs):
        wr, mid = B(h3[0]), B(h3[9])
        _segment(ho, wr, wr + (mid - wr) * 1.25, 1)
        ho.scale = (0.045, 0.018, ho.scale[2])
        for k in ("location", "rotation_quaternion", "scale"):
            ho.keyframe_insert(k, frame=frame)


# ---------------------------------------------------------------- camera

CAMERA_MOVES = {
    # start (distance, height, orbit deg) -> end
    "push_in": ((3.4, 1.35, 0), (2.5, 1.30, 0)),
    "orbit": ((3.0, 1.30, -14), (3.0, 1.30, 14)),
    "push_orbit": ((3.6, 1.40, -10), (2.9, 1.32, 8)),
    "static": ((3.0, 1.30, 0), (3.0, 1.30, 0)),
    # follows her hips while she walks toward the camera (camera dollies back), arcing from left to right
    "track_back": ((4.8, 1.45, -18), (3.5, 1.35, 12)),
}

# multi-key moves: (time 0..1, distance, height, orbit deg, pan deg, look height)
# pan turns the lens away from her (positive = to the right of frame), so pan 0 keeps her centred
CAMERA_PATHS = {
    # starts on the shop windows, pans across to find her, swings low around her, rises to a side tracking shot
    "pan_reveal_orbit": [
        (0.00, 4.8, 1.70, -16, -40, 1.35),
        (0.12, 4.7, 1.65, -15, -30, 1.30),
        (0.30, 4.4, 1.55, -10, 0, 1.15),
        (0.55, 3.7, 0.85, 15, 0, 1.30),
        (0.80, 3.1, 1.25, 60, 4, 1.20),
        (1.00, 2.9, 1.50, 80, 0, 1.25),
    ],
    # wide enough for high kicks; slow drift from her left to her right while following her
    "kata_drift": [
        (0.00, 4.6, 1.15, -25, 0, 1.05),
        (0.50, 4.4, 1.05, 0, 0, 1.05),
        (1.00, 4.3, 1.20, 25, 0, 1.05),
    ],
}
CAMERA_MOVES.update({k: None for k in CAMERA_PATHS})


def _ease(u):
    return u * u * (3 - 2 * u)


def make_camera(move, n, look_h=1.12, lens=42, handheld=0.0, targets=None):
    cam_data = bpy.data.cameras.new("cam")
    cam_data.lens = lens
    cam_data.sensor_fit = "VERTICAL"
    cam_data.sensor_height = 24
    cam = bpy.data.objects.new("cam", cam_data)
    bpy.context.scene.collection.objects.link(cam)
    bpy.context.scene.camera = cam
    rng = np.random.default_rng(7)
    shake = np.cumsum(rng.normal(0, 1, (n, 3)), 0)
    shake = (shake - np.linspace(shake[0], shake[-1], n)) * handheld
    ts = np.linspace(0, 1, n)
    if move in CAMERA_PATHS:
        keys = np.array(CAMERA_PATHS[move], dtype=float)
        cols = [np.interp(ts, keys[:, 0], keys[:, i]) for i in range(1, 6)]
        k = max(1, n // 16)   # smooth the corners so the move never stops dead at a key
        pad = [np.concatenate([np.full(k, c[0]), c, np.full(k, c[-1])]) for c in cols]
        cols = [np.convolve(c, np.ones(2 * k + 1) / (2 * k + 1), "valid") for c in pad]
        D, Hh, A, P, L = cols
    else:
        (d0, h0, a0), (d1, h1, a1) = CAMERA_MOVES[move]
        u = np.array([_ease(t) for t in ts])
        D, Hh, A = d0 + (d1 - d0) * u, h0 + (h1 - h0) * u, a0 + (a1 - a0) * u
        P, L = np.zeros(n), np.full(n, look_h)
    for f in range(n):
        d, h, a = D[f], Hh[f], math.radians(A[f])
        base = Vector((0, 0, 0)) if targets is None else Vector((targets[f][0], targets[f][1], 0))
        cam.location = base + Vector((d * math.sin(a), -d * math.cos(a), h)) + Vector(shake[f].tolist())
        target = base + Vector((0, 0, L[f]))
        look = target - cam.location
        if P[f]:
            look.rotate(Matrix.Rotation(-math.radians(P[f]), 3, "Z"))
        cam.rotation_mode = "QUATERNION"
        cam.rotation_quaternion = look.to_track_quat("-Z", "Y")
        cam.keyframe_insert("location", frame=f)
        cam.keyframe_insert("rotation_quaternion", frame=f)
    return cam


# ---------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bvh", required=True)
    ap.add_argument("--start", type=float, default=0.0)
    ap.add_argument("--dur", type=float, default=5.0)
    ap.add_argument("--set", default="bedroom", choices=["bedroom", "studio", "street", "milan", "dojo"])
    ap.add_argument("--camera", default="push_orbit", choices=list(CAMERA_MOVES))
    ap.add_argument("--handheld", type=float, default=0.004)
    ap.add_argument("--travel", type=float, default=1.0)
    ap.add_argument("--fps", type=int, default=16)
    ap.add_argument("--size", default="720x1280")
    ap.add_argument("--out", default="scene_out")
    ap.add_argument("--far", type=float, default=6.0)
    a = ap.parse_args()
    W, H = (int(v) for v in a.size.split("x"))
    clip = Clip(a.bvh, start=a.start, duration=a.dur, travel=a.travel)
    n = int(round(a.dur * a.fps)) + 1
    n = 4 * round((n - 1) / 4) + 1

    _clear()
    sc = bpy.context.scene
    sc.render.engine = "CYCLES"
    sc.cycles.device = "CPU"
    sc.cycles.samples = 1
    sc.cycles.use_denoising = False
    sc.render.resolution_x, sc.render.resolution_y = W, H
    sc.render.image_settings.file_format = "PNG"
    sc.view_settings.view_transform = "Standard"
    sc.frame_start, sc.frame_end = 0, n - 1
    world = bpy.data.worlds.new("w"); sc.world = world
    world.color = (0, 0, 0)
    mat = _depth_material(1.5, a.far)
    build_set(a.set, mat)
    parts = build_body(mat)

    frames = []
    for f in range(n):
        body, hands3d, head_c, hR = clip.points(min(clip.duration, f / a.fps))
        pose_body(parts, body, hands3d, head_c, hR, f)
        frames.append((body, hands3d, head_c))
    targets = None
    if a.camera == "track_back" or a.camera in CAMERA_PATHS:
        hips = np.array([B((fr[0][8] + fr[0][11]) / 2) for fr in frames])   # mid-hip in Blender coords
        k = max(1, a.fps // 2)
        sm = np.array([hips[max(0, i - k):i + k + 1].mean(0) for i in range(n)])  # smooth out the walk bob
        targets = [(p[0], p[1]) for p in sm]
    cam = make_camera(a.camera, n, handheld=a.handheld, targets=targets)

    os.makedirs(a.out, exist_ok=True)
    dd = os.path.join(a.out, "depth_frames"); pd = os.path.join(a.out, "pose_frames"); cd = os.path.join(a.out, "combo_frames")
    for d in (dd, pd, cd):
        shutil.rmtree(d, ignore_errors=True); os.makedirs(d)
    for f in range(n):
        sc.frame_set(f)
        sc.render.filepath = os.path.join(dd, f"{f:04d}.png")
        bpy.ops.render.render(write_still=True)
        # pose from the same camera
        body, hands3d, head_c = frames[f]

        def proj(pts):
            out = []
            for p in pts:
                v = world_to_camera_view(sc, cam, B(p))
                out.append((v.x * W, (1 - v.y) * H, v.z))
            return np.array(out)

        bp = proj(body)
        vis = bp[:, 2] > 0.15
        camp = np.array([cam.location.x, cam.location.z, -cam.location.y])   # back to maya_pose axes
        to_cam = camp - head_c; to_cam /= np.linalg.norm(to_cam)
        for name in FACE:
            j = NAMES.index(name)
            v = body[j] - head_c; v /= np.linalg.norm(v)
            vis[j] = vis[j] and float(v @ to_cam) > (-0.35 if name.endswith("ear") else 0.15)
        img = draw_pose(bp[:, :2], vis, (W, H))
        hp = [proj(h) for h in hands3d]
        draw_hands(img, [h[:, :2] for h in hp], [bool((h[:, 2] > 0.15).all()) for h in hp])
        img.save(os.path.join(pd, f"{f:04d}.png"))
        dep = Image.open(os.path.join(dd, f"{f:04d}.png")).convert("RGB")
        mask = img.convert("L").point(lambda v: 255 if v > 0 else 0)
        combo = dep.copy(); combo.paste(img, (0, 0), mask)
        combo.save(os.path.join(cd, f"{f:04d}.png"))
    for name, d in (("depth", dd), ("pose", pd), ("combo", cd)):
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", str(a.fps), "-i",
                        os.path.join(d, "%04d.png"), "-c:v", "libx264", "-pix_fmt", "yuv420p",
                        "-crf", "14", os.path.join(a.out, name + ".mp4")], check=True)
    # room-only depth (mannequin hidden): guides the start photo's room without forcing a dummy body shape
    objs, torso, head, neck, hands = parts
    for o in [v[0] for v in objs.values()] + torso + [head, neck] + hands:
        o.hide_render = True
    sc.frame_set(0)
    sc.render.filepath = os.path.join(a.out, "first_room_depth.png")
    bpy.ops.render.render(write_still=True)
    shutil.copy(os.path.join(dd, "0000.png"), os.path.join(a.out, "first_depth.png"))
    shutil.copy(os.path.join(pd, "0000.png"), os.path.join(a.out, "first_pose.png"))
    print(f"{n} frames -> {a.out}")


if __name__ == "__main__":
    main()
