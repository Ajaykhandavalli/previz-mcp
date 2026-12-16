"""Bake Mesh2Motion human animations into Previz motion data.

Mesh2Motion (https://github.com/Mesh2Motion/mesh2motion-app): code MIT, models,
rigs and animations CC0. Its .glb files use meshopt compression, which Blender
cannot read, so decode them first:

    npx @gltf-transform/cli copy in.glb out.glb      (for every animation)

Then run with Blender's Python (pip bpy):

    python tools/m2m_bake.py <decoded animations dir> <mesh2motion manifest.json> previz/m2m

Writes human.npz (per move: P points, R head rotation, H hand points) and moves.json.
Coordinates are written like a CMU BVH: Y up, the person faces +Z, frame 0 is the rest pose.
"""
import json
import os
import re
import sys

import bpy
import numpy as np

PTS = {   # Previz/CMU name -> (bone, head or tail)
    "Hips": ("pelvis", "head"), "Head": ("head", "head"), "HeadEnd": ("head_leaf", "tail"),
    "LeftUpLeg": ("thigh_l", "head"), "LeftLeg": ("calf_l", "head"), "LeftFoot": ("foot_l", "head"),
    "LeftToeBase": ("ball_l", "head"), "LeftToeEnd": ("ball_leaf_l", "head"),
    "RightUpLeg": ("thigh_r", "head"), "RightLeg": ("calf_r", "head"), "RightFoot": ("foot_r", "head"),
    "RightToeBase": ("ball_r", "head"), "RightToeEnd": ("ball_leaf_r", "head"),
    "LeftArm": ("upperarm_l", "head"), "LeftForeArm": ("lowerarm_l", "head"), "LeftHand": ("hand_l", "head"),
    "RightArm": ("upperarm_r", "head"), "RightForeArm": ("lowerarm_r", "head"), "RightHand": ("hand_r", "head"),
    "Neck": ("neck_01", "head"), "Chest": ("spine_03", "head"),
}
NAMES = list(PTS)
FING = ["thumb", "index", "middle", "ring", "pinky"]


def hand_bones(s):
    out = [("hand_" + s, "head")]
    for f in FING:
        out += [(f"{f}_01_{s}", "head"), (f"{f}_02_{s}", "head"), (f"{f}_03_{s}", "head"), (f"{f}_04_leaf_{s}", "head")]
    return out


HANDS = [hand_bones("r"), hand_bones("l")]
C = np.array([[1, 0, 0], [0, 0, 1], [0, -1, 0]], float)    # Blender (Z up, faces -Y) -> Y up, faces +Z


def snake(n):
    return re.sub(r"_+", "_", re.sub(r"[^a-z0-9]+", "_", n.lower())).strip("_")


def sample(arm, rest=False):
    M = np.array(arm.matrix_world)
    def at(bone, end):
        if rest:
            b = arm.data.bones[bone]
            v = b.head_local if end == "head" else b.tail_local
        else:
            pb = arm.pose.bones[bone]
            v = pb.head if end == "head" else pb.tail
        p = M @ np.array([v[0], v[1], v[2], 1.0])
        return C @ p[:3]
    P = np.array([at(*PTS[n]) for n in NAMES])
    H = np.array([[at(*b) for b in hb] for hb in HANDS])
    if rest:
        R = C @ (M[:3, :3] @ np.array(arm.data.bones["head"].matrix_local)[:3, :3]) @ C.T
    else:
        R = C @ (M[:3, :3] @ np.array(arm.pose.bones["head"].matrix)[:3, :3]) @ C.T
    return P, R, H


def _wmedian(x, w):
    o = np.argsort(x); c = np.cumsum(w[o])
    return float(x[o][np.searchsorted(c, c[-1] / 2)])


def planted_speed(P, fps):
    """Ground speed of an in-place cycle (x, z per second): the speed that stops the feet sliding.
    Each toe and heel votes with its backward speed, weighted by how close it is to the floor."""
    Q = P[1:]
    ks = [NAMES.index(n) for n in ("LeftToeBase", "RightToeBase", "LeftFoot", "RightFoot")]
    vs, ws = [], []
    for k in ks:
        y = Q[:, k, 1]
        h = (y[:-1] + y[1:]) / 2 - Q[:, ks, 1].min()
        vs.append(-(Q[1:, k][:, [0, 2]] - Q[:-1, k][:, [0, 2]]) * fps)
        ws.append(np.exp(-np.maximum(h, 0) / 0.015))
    v, w = np.concatenate(vs), np.concatenate(ws)
    if w.sum() < 2:
        return np.zeros(2)
    return np.array([_wmedian(v[:, 0], w), _wmedian(v[:, 1], w)])


def is_cycle(P):
    """End pose matches the start pose (after removing drift): the clip can repeat."""
    a, b = P[1] - P[1, 0], P[-1] - P[-1, 0]
    return float(np.sqrt(((a - b) ** 2).sum(-1).mean())) < 0.06


def main(src, manifest, out):
    man = json.load(open(manifest))["rigs"]["human"]["animations"]
    os.makedirs(out, exist_ok=True)
    arrays, index = {}, {}
    for a in man:
        fn = os.path.join(src, os.path.basename(a["file"]))
        bpy.ops.wm.read_factory_settings(use_empty=True)
        bpy.ops.import_scene.gltf(filepath=fn)
        arm = [o for o in bpy.data.objects if o.type == "ARMATURE"][0]
        act = arm.animation_data.action if arm.animation_data else None
        f0, f1 = (int(act.frame_range[0]), int(act.frame_range[1])) if act else (0, 0)
        frames = [sample(arm, rest=True)]
        sc = bpy.context.scene
        for f in range(f0, f1 + 1):
            sc.frame_set(f)
            bpy.context.view_layer.update()
            frames.append(sample(arm))
        P = np.array([x[0] for x in frames]); R = np.array([x[1] for x in frames]); H = np.array([x[2] for x in frames])
        fps = float(a.get("fps", 24))
        name = snake(a["name"])
        travel = None
        cycle = bool(a.get("loop")) or is_cycle(P)
        if cycle and not a.get("root_motion"):
            v = planted_speed(P, fps)
            if np.hypot(*v) > 0.25:     # an in-place walk/run: make it travel at the speed its feet show
                t = np.arange(len(P) - 1) / fps
                off = np.zeros((len(P) - 1, 3)); off[:, 0] = v[0] * t; off[:, 2] = v[1] * t
                P[1:] += off[:, None, :]; H[1:] += off[:, None, None, :]
                travel = [round(float(v[0]), 3), round(float(v[1]), 3)]
        moved = float(np.hypot(*(P[-1, 0, [0, 2]] - P[1, 0, [0, 2]])))
        arrays[name + "/P"] = P.astype(np.float32)
        arrays[name + "/R"] = R.astype(np.float32)
        arrays[name + "/H"] = H.astype(np.float32)
        index[name] = dict(source=a["name"], tags=a.get("tags", []), loop=cycle,
                           root_motion=bool(a.get("root_motion")), fps=fps, frames=len(P) - 1,
                           duration=round((len(P) - 2) / fps, 3), travels=bool(travel) or moved > 0.4,
                           synthetic_speed=travel)
        print(name, len(P) - 1, travel, round(moved, 2), flush=True)
    np.savez_compressed(os.path.join(out, "human.npz"), **arrays)
    json.dump(dict(names=NAMES, hands=[[b for b, _ in hb] for hb in HANDS], moves=index,
                   credit="Mesh2Motion (mesh2motion.org) human animations, CC0 1.0"),
              open(os.path.join(out, "moves.json"), "w"), indent=0)


if __name__ == "__main__":
    main(*sys.argv[1:4])
