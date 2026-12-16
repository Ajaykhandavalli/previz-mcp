"""Skinned low-poly people (Mesh2Motion, CC0) for the Blender guide videos.

The engine works out joint points (body, 21 points per hand, head centre) for every frame. This module
loads a rigged character from m2m/figures/<name>.glb and poses its skeleton from those points, so the
depth and clay videos show a real body shape (head, hair, clothes, hands, feet) instead of cylinders.
It mirrors the Figure class in studio.html, so Studio and the guide videos agree.
"""
import os

import bpy
import numpy as np
from mathutils import Matrix, Vector

from .bvh import ALL

FIG_DIR = os.path.join(os.path.dirname(__file__), "m2m", "figures")
DEFAULTS = ["psx-female-09", "psx-10", "psx-06", "psx-female-08", "psx-15"]
FINGER_BASE = dict(thumb=1, index=5, middle=9, ring=13, pinky=17)
J = {n: k for k, n in enumerate(ALL)}


def _frame(side, main):
    """3x3 rotation whose z axis is `main` and x axis is `side` made square to it."""
    z = Vector(main).normalized()
    x = Vector(side) - z * Vector(side).dot(z)
    x.normalize()
    return Matrix((x, z.cross(x), z)).transposed()


def _rot4(R3, at):
    m = R3.to_4x4()
    m.translation = at
    return m


class Body:
    def __init__(self, figure, height, prefix, mat):
        path = os.path.join(FIG_DIR, figure + ".glb")
        if not os.path.exists(path):
            raise ValueError(f"unknown figure '{figure}'")
        self.figure = figure
        before = set(bpy.data.objects)
        bpy.ops.import_scene.gltf(filepath=path)
        new = [o for o in bpy.data.objects if o not in before]
        self.arm = next(o for o in new if o.type == "ARMATURE")
        self.meshes = []
        for o in new:
            if o.type == "MESH" and o.name.startswith("Icosphere"):
                bpy.data.objects.remove(o, do_unlink=True)      # helper spheres in the source files, never shown
                continue
            o.name = prefix + "fig_" + o.name
            if o.type == "MESH":
                o.data.materials.clear()
                o.data.materials.append(mat)
                self.meshes.append(o)
        bones = self.arm.data.bones
        self.rest = {b.name: b.matrix_local.copy() for b in bones}
        self.order = []
        self.aim_dir = {}       # rest direction from each bone's head to its child's head (bone space-free, armature axes)
        for bb in bones:
            kids = [c for c in bb.children]
            if kids:
                self.aim_dir[bb.name] = (kids[0].matrix_local.translation - bb.matrix_local.translation).normalized()

        def walk(b):
            self.order.append(b)
            for c in b.children:
                walk(c)
        for b in bones:
            if b.parent is None:
                walk(b)
        H = lambda n: self.rest[n].translation.copy()
        mid = lambda a, b: (H(a) + H(b)) / 2
        hip = mid("thigh_l", "thigh_r")
        up = mid("upperarm_l", "upperarm_r") - hip
        self.FpI = _frame(H("thigh_l") - H("thigh_r"), up).inverted()
        self.FcI = _frame(H("upperarm_l") - H("upperarm_r"), up).inverted()
        self.FhI = _frame(Vector((1, 0, 0)), Vector((0, -1, 0)).cross(Vector((1, 0, 0)))).inverted()   # faces -y, left = +x
        self.FhandI = {s: _frame(H("index_01_" + s) - H("pinky_01_" + s), H("middle_01_" + s) - H("hand_" + s)).inverted()
                       for s in "lr"}
        self.hip_off = hip - H("pelvis")
        top = 2 * H("head_leaf").z - H("head").z
        self.scale = height * 0.94 / top
        self.arm.matrix_world = Matrix.Diagonal((self.scale, self.scale, self.scale, 1.0))
        self.inv = self.arm.matrix_world.inverted()

    def pose(self, body, hands, head_c, frame, B):
        """Pose the skeleton from one frame of joint points (engine coordinates) and key it."""
        inv = self.inv
        P = lambda n: inv @ B(body[J[n]])
        Hd = lambda h, k: inv @ B(hands[h][k])
        hc = inv @ B(head_c)
        hipR, hipL, shR, shL = P("r_hip"), P("l_hip"), P("r_shoulder"), P("l_shoulder")
        hcen, neck = (hipR + hipL) / 2, (shR + shL) / 2
        has_x = len(body) > J["waist"]
        wst = P("waist") if has_x else None
        up_lo = (wst - hcen) if has_x else (neck - hcen)
        up_hi = (neck - wst) if has_x else (neck - hcen)
        Dp = (_frame(hipL - hipR, up_lo) @ self.FpI).to_quaternion()
        Dc = (_frame(shL - shR, up_hi) @ self.FcI).to_quaternion()
        eR, eL = P("r_ear"), P("l_ear")
        side = eL - eR
        fwd = P("nose") - (eR + eL) / 2
        Dh = (_frame(side, fwd.cross(side)) @ self.FhI).to_quaternion()
        rules = {}
        rules["pelvis"] = ("frame", Dp, hcen - Dp.to_matrix() @ self.hip_off)
        rules["spine_01"] = ("frame", Dp.slerp(Dc, 0.33), None)
        rules["spine_02"] = ("frame", Dp.slerp(Dc, 0.66), None)
        rules["spine_03"] = ("frame", Dc, None)
        rules["neck_01"] = ("aim", neck, hc)
        rules["head"] = ("frame", Dh, None)
        for h, s in enumerate("rl"):
            S, E, Wr = P(s + "_shoulder"), P(s + "_elbow"), P(s + "_wrist")
            rules["upperarm_" + s] = ("aim", S, E)
            rules["lowerarm_" + s] = ("aim", E, Wr)
            Fh = _frame(Hd(h, 5) - Hd(h, 17), Hd(h, 9) - Hd(h, 0)) @ self.FhandI[s]
            rules["hand_" + s] = ("frame", Fh.to_quaternion(), None)
            for f, b in FINGER_BASE.items():
                for j in (1, 2, 3):
                    rules[f"{f}_0{j}_{s}"] = ("aim", Hd(h, b + j - 1), Hd(h, b + j))
            rules["thigh_" + s] = ("aim", P(s + "_hip"), P(s + "_knee"))
            rules["calf_" + s] = ("aim", P(s + "_knee"), P(s + "_ankle"))
            if has_x:
                rules["foot_" + s] = ("aim", P(s + "_ankle"), P(s + "_toe"))
        PM = {}
        pbs = self.arm.pose.bones
        for b in self.order:
            rest = self.rest[b.name]
            M0 = PM[b.parent.name] @ self.rest[b.parent.name].inverted() @ rest if b.parent else rest.copy()
            rule = rules.get(b.name)
            if rule is None:
                D = M0
            elif rule[0] == "aim":
                d1 = rule[2] - rule[1]
                if d1.length < 1e-6:
                    D = M0
                else:
                    d0 = (M0.to_3x3() @ rest.to_3x3().inverted() @ self.aim_dir[b.name]) if b.name in self.aim_dir else M0.to_3x3().col[1]
                    R = d0.rotation_difference(d1).to_matrix()
                    D = _rot4(R @ M0.to_3x3(), M0.translation)
            else:
                at = rule[2] if rule[2] is not None else M0.translation
                D = _rot4(rule[1].to_matrix() @ rest.to_3x3(), at)
            PM[b.name] = D
            basis = M0.inverted() @ D
            pb = pbs[b.name]
            pb.rotation_mode = "QUATERNION"
            pb.rotation_quaternion = basis.to_quaternion()
            pb.keyframe_insert("rotation_quaternion", frame=frame)
            if b.name == "pelvis":
                pb.location = basis.translation
                pb.keyframe_insert("location", frame=frame)

    def hide(self, on):
        for o in self.meshes:
            o.hide_render = on


def figure_for(spec, i):
    return spec.get("figure") or DEFAULTS[i % len(DEFAULTS)]
