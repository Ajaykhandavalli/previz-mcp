"""Custom motion: keyed pose layers on top of a motion-capture move.

A move can carry "layers": a list of keys, each at a time t (seconds from the start of the move).
A key sets any of these controls (all optional). Missing controls stay as the motion capture does them.

  torso   {"bend": deg forward, "side": deg lean to her left (+) / right (-), "turn": deg to her left (+)}
  head    {"nod": deg down (+) / up (-), "tilt": deg to her left (+), "turn": deg to her left (+)}
  hips    {"down": m, "forward": m, "left": m}          feet stay planted (crouch, sit, lunge)
  shoulders {"up": m}                                    shrug
  arm_l / arm_r  angles {"side": deg out from the body (90 = level), "front": deg forward (90 = level,
                          180 = straight up), "elbow": deg bend (0 = straight),
                          "twist": deg the forearm turns from bending forward (0) to bending up (90), e.g. a wave}
                 or reach {"to": anchor, "forward": m, "up": m, "left": m}  (anchor list below) or
                    {"forward": m, "up": m, "left": m} measured from the floor under her pelvis, or
                    {"at": [forward, left, up]}: the wrist at that point, from the floor under her pelvis
                    (what dragging a hand in Previz Studio writes)
  leg_l / leg_r  {"lift": m, "forward": m, "out": m}      move that foot (knee bends by itself), or
                 {"at": [forward, left, up]}               put the ankle at that point, from the floor under her pelvis
  hand_l / hand_r {"shape": relaxed|open|fist|point|peace|thumbs_up|cup|claw}
  w        weight 0-1 of this key's arm/leg/hand controls against the motion capture (default 1)
  pose     a named pose from POSES (its controls fill in what the key does not set)

Values ease smoothly from key to key and hold after the last key. Hand and foot positions follow a smooth
curve through all their keys (no stop at each key; it slows only where it holds still or at the first and
last key), and a foot that moves along the floor between two keys lifts in a small step. Before a control's first key the
motion capture plays, and the control eases in over the 0.5 s before that key (a key at t=0 is there
from the start). A key with w=0 hands a control back to the motion capture. Body-relative directions
(forward, left, up) are hers, so they keep working whichever way she faces in the shot.
Internally all points are in "maya" axes (y up).
"""
import math

import numpy as np

from .bvh import NAMES, FACE, _hand_points

I = {n: k for k, n in enumerate(NAMES)}
FACE_IDX = [I[n] for n in ("nose", "r_eye", "l_eye", "r_ear", "l_ear")]
UPPER = [I[n] for n in ("neck", "r_shoulder", "r_elbow", "r_wrist", "l_shoulder", "l_elbow", "l_wrist")] + FACE_IDX

LEAD_IN = 0.5

LIMITS = {
    ("torso", "bend"): (-30, 90), ("torso", "side"): (-40, 40), ("torso", "turn"): (-75, 75),
    ("head", "nod"): (-50, 65), ("head", "tilt"): (-40, 40), ("head", "turn"): (-85, 85),
    ("hips", "down"): (-0.05, 0.7), ("hips", "forward"): (-0.45, 0.45), ("hips", "left"): (-0.3, 0.3),
    ("shoulders", "up"): (-0.03, 0.08),
    ("arm", "side"): (-20, 180), ("arm", "twist"): (-90, 120), ("arm", "front"): (-60, 185), ("arm", "elbow"): (0, 150),
    ("leg", "lift"): (0, 0.9), ("leg", "forward"): (-0.8, 0.9), ("leg", "out"): (-0.3, 0.6),
}
SHAPES = {   # curl multipliers: thumb, index, middle, ring, pinky  (1 = relaxed)
    "relaxed": (1, 1, 1, 1, 1), "open": (0.1, 0.05, 0.05, 0.05, 0.05), "fist": (2.0, 3.4, 3.4, 3.4, 3.4),
    "point": (2.0, 0.0, 3.4, 3.4, 3.4), "peace": (2.0, 0.0, 0.0, 3.4, 3.4), "thumbs_up": (-0.4, 3.4, 3.4, 3.4, 3.4),
    "cup": (1.4, 1.8, 1.8, 1.8, 1.8), "claw": (1.2, 2.2, 2.2, 2.2, 2.2),
}
ANCHORS = ["head_top", "forehead", "face", "mouth", "chin", "ear_l", "ear_r", "neck", "shoulder_l", "shoulder_r",
           "chest", "chest_l", "chest_r", "belly", "hip_l", "hip_r", "pocket_l", "pocket_r", "back", "knee_l",
           "knee_r", "hand_l", "hand_r", "elbow_l", "elbow_r"]

POSES = {
    "neutral": dict(desc="Arms relaxed at the sides", arm_l=dict(side=8, front=4, elbow=10), arm_r=dict(side=8, front=4, elbow=10)),
    "hands_on_hips": dict(desc="Both hands on hips, elbows out", arm_l=dict(to="hip_l"), arm_r=dict(to="hip_r"),
                          hand_l=dict(shape="open"), hand_r=dict(shape="open")),
    "arms_crossed": dict(desc="Arms folded across the chest", arm_l=dict(to="chest_r", up=-0.12, forward=0.12, left=-0.06),
                         arm_r=dict(to="chest_l", up=-0.07, forward=0.05, left=0.07)),
    "phone_to_ear_r": dict(desc="Right hand holds a phone to the right ear", arm_r=dict(to="ear_r", forward=0.02),
                           hand_r=dict(shape="cup"), head=dict(tilt=-6)),
    "hand_on_chest_r": dict(desc="Right hand flat on the chest (sincere, touched)", arm_r=dict(to="chest_l", forward=0.05),
                            hand_r=dict(shape="open")),
    "point_forward_r": dict(desc="Points forward with the right hand", arm_r=dict(side=12, front=85, elbow=8), hand_r=dict(shape="point")),
    "hands_up": dict(desc="Both hands up (surrender, celebrate)", arm_l=dict(side=35, front=150, elbow=40),
                     arm_r=dict(side=35, front=150, elbow=40), hand_l=dict(shape="open"), hand_r=dict(shape="open")),
    "cover_face": dict(desc="Hides the face in both hands", arm_l=dict(to="face", forward=0.04, left=0.04),
                       arm_r=dict(to="face", forward=0.04, left=-0.04), head=dict(nod=20), torso=dict(bend=10),
                       hand_l=dict(shape="open"), hand_r=dict(shape="open")),
    "thinking": dict(desc="Hand on chin, other arm across the waist", arm_r=dict(to="chin", forward=0.04),
                     arm_l=dict(to="belly", left=-0.1, forward=0.08), hand_r=dict(shape="fist"), head=dict(tilt=6, nod=-5)),
    "shrug": dict(desc="Shrug: palms up, shoulders raised", shoulders=dict(up=0.05),
                  arm_l=dict(side=25, front=20, elbow=95), arm_r=dict(side=25, front=20, elbow=95),
                  hand_l=dict(shape="open"), hand_r=dict(shape="open"), head=dict(tilt=8)),
    "hands_in_pockets": dict(desc="Hands in front trouser pockets", arm_l=dict(to="pocket_l"), arm_r=dict(to="pocket_r"),
                             hand_l=dict(shape="cup"), hand_r=dict(shape="cup")),
    "hands_together": dict(desc="Palms together in front of the chest (thanks, please)",
                           arm_l=dict(to="chest", forward=0.22, left=0.015), arm_r=dict(to="chest", forward=0.22, left=-0.015),
                           hand_l=dict(shape="open"), hand_r=dict(shape="open"), head=dict(nod=10)),
    "crouch": dict(desc="Low crouch, feet planted", hips=dict(down=0.38, forward=-0.1), torso=dict(bend=30)),
    "sit": dict(desc="Sitting on a chair about 45 cm high (add a box under her)", hips=dict(down=0.42, forward=-0.32),
                torso=dict(bend=-5), leg_l=dict(forward=0.1), leg_r=dict(forward=0.1)),
    "lean_back": dict(desc="Leans back, relaxed and confident", torso=dict(bend=-12), head=dict(nod=-6)),
    "look_down": dict(desc="Looks down at the ground or a phone", head=dict(nod=40), torso=dict(bend=8)),
    "wave_up_r": dict(desc="Right hand raised for a wave (key it twice with elbow 70/100 to wave)",
                      arm_r=dict(side=70, front=30, elbow=85, twist=85), hand_r=dict(shape="open")),
}
GESTURES = {   # keyed macros: list of (time offset s, controls)
    "wave_r": dict(desc="Waves with the right hand (2.2 s)", keys=[
        (0.0, dict(arm_r=dict(side=60, front=25, elbow=80, twist=85), hand_r=dict(shape="open"))),
        (0.4, dict(arm_r=dict(side=78, front=25, elbow=60, twist=85))), (0.75, dict(arm_r=dict(side=62, front=25, elbow=105, twist=85))),
        (1.1, dict(arm_r=dict(side=78, front=25, elbow=60, twist=85))), (1.45, dict(arm_r=dict(side=62, front=25, elbow=105, twist=85))),
        (2.2, dict(arm_r=dict(side=8, front=4, elbow=10), w=0.0))]),
    "nod_yes": dict(desc="Nods yes twice (1.4 s)", keys=[(0.0, dict(head=dict(nod=0))), (0.3, dict(head=dict(nod=18))),
                    (0.6, dict(head=dict(nod=-4))), (0.9, dict(head=dict(nod=16))), (1.4, dict(head=dict(nod=0)))]),
    "shake_no": dict(desc="Shakes head no (1.6 s)", keys=[(0.0, dict(head=dict(turn=0))), (0.35, dict(head=dict(turn=-25))),
                     (0.7, dict(head=dict(turn=25))), (1.05, dict(head=dict(turn=-20))), (1.6, dict(head=dict(turn=0)))]),
    "look_around": dict(desc="Looks left, then right, worried (2.4 s)", keys=[(0.0, dict(head=dict(turn=0))),
                        (0.7, dict(head=dict(turn=55, nod=-5), torso=dict(turn=15))), (1.6, dict(head=dict(turn=-55, nod=-5), torso=dict(turn=-15))),
                        (2.4, dict(head=dict(turn=0), torso=dict(turn=0)))]),
    "clap": dict(desc="Claps four times (2 s)", keys=[(0.0, dict(arm_l=dict(to="chest", forward=0.3, left=0.12), arm_r=dict(to="chest", forward=0.3, left=-0.12), hand_l=dict(shape="open"), hand_r=dict(shape="open")))] +
                 [(0.25 + 0.4 * k + d, dict(arm_l=dict(to="chest", forward=0.3, left=g), arm_r=dict(to="chest", forward=0.3, left=-g)))
                  for k in range(4) for d, g in ((0.0, 0.015), (0.2, 0.12))]),
    "shrug": dict(desc="Quick shrug (1.2 s)", keys=[(0.0, dict()), (0.4, dict(pose="shrug")), (0.8, dict(pose="shrug")),
                  (1.2, dict(pose="neutral", w=0.0))]),
}


SIDE_SIGN, FRONT_SIGN = 1, 1   # fixed by the unit test below


def _rot(axis, deg):
    """Rotation matrix about a unit axis (Rodrigues)."""
    a = np.asarray(axis, float); a = a / (np.linalg.norm(a) + 1e-12)
    th = math.radians(deg); c, s = math.cos(th), math.sin(th)
    K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return np.eye(3) + s * K + (1 - c) * K @ K


def _align(u, v):
    """Rotation taking direction u to direction v."""
    u = u / (np.linalg.norm(u) + 1e-12); v = v / (np.linalg.norm(v) + 1e-12)
    c = float(np.clip(u @ v, -1, 1))
    ax = np.cross(u, v)
    if np.linalg.norm(ax) < 1e-8:
        return np.eye(3) if c > 0 else _rot(np.array([0, 1.0, 0]) if abs(u[1]) < 0.9 else np.array([1.0, 0, 0]), 180)
    return _rot(ax, math.degrees(math.acos(c)))


def _norm(v):
    return v / (np.linalg.norm(v) + 1e-12)


def _ease(t):
    t = min(1.0, max(0.0, t))
    return t * t * (3 - 2 * t)


def _clamp(group, key, v, warn):
    lo, hi = LIMITS.get((group, key), (-1e9, 1e9))
    if v < lo or v > hi:
        warn.add(f"{group}.{key}={v:g} limited to {lo:g}..{hi:g}")
        return min(hi, max(lo, v))
    return v


def ik2(S, Wt, L1, L2, pole):
    """Two-bone IK: elbow/knee position for root S, end target Wt, pole hint point. Returns (E, W, reached)."""
    d = Wt - S
    dist = float(np.linalg.norm(d))
    dirv = _norm(d) if dist > 1e-6 else np.array([0, -1.0, 0])
    lo, hi = abs(L1 - L2) + 1e-3, (L1 + L2) * 0.999
    reached = dist <= hi + 0.02
    dist = min(hi, max(lo, dist))
    W = S + dirv * dist
    a = (L1 * L1 - L2 * L2 + dist * dist) / (2 * dist)
    h = math.sqrt(max(0.0, L1 * L1 - a * a))
    p = pole - S
    perp = p - dirv * (p @ dirv)
    if np.linalg.norm(perp) < 1e-6:
        perp = np.cross(dirv, np.array([1.0, 0, 0]))
    E = S + dirv * a + _norm(perp) * h
    return E, W, reached


# ---------------------------------------------------------------- key normalisation

def expand(layers, gestures_at=None):
    """Turn a move's layers (keys, poses, gestures) into a sorted list of plain keys."""
    keys = []
    for k in layers or []:
        k = dict(k)
        if "gesture" in k:
            g = GESTURES.get(k["gesture"])
            if g is None:
                raise ValueError(f"unknown gesture '{k['gesture']}'. Gestures: {', '.join(GESTURES)}")
            t0 = float(k.get("t", 0))
            for dt, ctl in g["keys"]:
                kk = dict(ctl); kk["t"] = t0 + dt
                keys.append(kk)
            continue
        if "t" not in k:
            raise ValueError("every layer key needs 't' (seconds from the start of the move)")
        keys.append(k)
    out = []
    for k in keys:
        k = dict(k)
        if "pose" in k:
            p = POSES.get(k["pose"])
            if p is None:
                raise ValueError(f"unknown pose '{k['pose']}'. Poses: {', '.join(POSES)}")
            for c, v in p.items():
                if c != "desc" and c not in k:
                    k[c] = dict(v)
        for c in k:
            if c in ("t", "w", "pose"):
                continue
            if c not in ("torso", "head", "hips", "shoulders", "arm_l", "arm_r", "leg_l", "leg_r", "hand_l", "hand_r"):
                raise ValueError(f"unknown layer control '{c}'")
            if c.startswith("hand") and k[c].get("shape", "relaxed") not in SHAPES:
                raise ValueError(f"unknown hand shape '{k[c].get('shape')}'. Shapes: {', '.join(SHAPES)}")
            if c.startswith("arm") and "to" in k[c] and k[c]["to"] not in ANCHORS:
                raise ValueError(f"unknown reach anchor '{k[c]['to']}'. Anchors: {', '.join(ANCHORS)}")
            if (c.startswith("arm") or c.startswith("leg")) and "at" in k[c]:
                at = k[c]["at"]
                if not (isinstance(at, (list, tuple)) and len(at) == 3 and all(isinstance(x, (int, float)) for x in at)
                        and abs(at[0]) <= 1.5 and abs(at[1]) <= 1.5 and -0.2 <= at[2] <= 2.6):
                    raise ValueError(f"{c}.at must be [forward, left, up] in metres from the floor under her pelvis")
        out.append(k)
    if len(out) > 400:
        raise ValueError("too many layer keys (400 max)")
    out.sort(key=lambda k: float(k["t"]))
    return out


# ---------------------------------------------------------------- the rig

class Rig:
    def __init__(self, keys, fix=None):
        self.keys = keys
        self.fix = fix or {}      # constant corrections of the base clip, e.g. {"head": {"turn": 28}}
        self.warn = set()
        self.ctrl = {}
        for c in ("torso", "head", "hips", "shoulders", "arm_l", "arm_r", "leg_l", "leg_r", "hand_l", "hand_r"):
            ks = [(float(k["t"]), k[c], float(k.get("w", 1.0))) for k in keys if c in k]
            if ks:
                self.ctrl[c] = ks

    def _span(self, c, t):
        """Neighbouring keys of control c around time t and the eased blend factor."""
        ks = self.ctrl[c]
        t0 = ks[0][0]
        if t <= t0:
            if t0 <= 1e-6:
                return ks[0], ks[0], 0.0
            lead = min(LEAD_IN, t0)            # ease in from the motion capture before the first key
            pre = (t0 - lead, {}, 0.0)
            if t <= t0 - lead:
                return pre, pre, 0.0
            return pre, ks[0], _ease((t - (t0 - lead)) / lead)
        for a, b in zip(ks, ks[1:]):
            if a[0] <= t <= b[0]:
                return a, b, _ease((t - a[0]) / max(1e-3, b[0] - a[0]))
        return ks[-1], ks[-1], 0.0

    def _curve(self, c, t, point):
        """Smooth curve through the positions of control c's keys (point(key) -> 3-vector) at time t.
        Returns None outside the keyed span (the caller eases in/out of the motion capture there)."""
        ks = self.ctrl[c]
        for i in range(len(ks) - 1):
            if ks[i][0] <= t <= ks[i + 1][0]:
                break
        else:
            return None
        t1, t2 = ks[i][0], ks[i + 1][0]
        P1, P2 = point(ks[i][1]), point(ks[i + 1][1])
        dt = max(1e-3, t2 - t1)

        def tangent(j, Pj):
            if j <= 0 or j >= len(ks) - 1:
                return np.zeros(3)                      # first and last key: ease
            Pa, Pb = point(ks[j - 1][1]), point(ks[j + 1][1])
            if np.linalg.norm(Pj - Pa) < 1e-3 or np.linalg.norm(Pb - Pj) < 1e-3:
                return np.zeros(3)                      # next to a hold: stop there, no overshoot
            return (Pb - Pa) / max(1e-3, ks[j + 1][0] - ks[j - 1][0])
        m1, m2 = tangent(i, P1) * dt, tangent(i + 1, P2) * dt
        u = (t - t1) / dt
        if not m1.any() and not m2.any():
            u = _ease(u)
            return P1 * (1 - u) + P2 * u
        u2, u3 = u * u, u * u * u
        return (2 * u3 - 3 * u2 + 1) * P1 + (u3 - 2 * u2 + u) * m1 + (-2 * u3 + 3 * u2) * P2 + (u3 - u2) * m2

    def _scalar(self, c, t, group):
        a, b, u = self._span(c, t)
        keys = set(a[1]) | set(b[1])
        return {k: _clamp(group, k, float(a[1].get(k, 0)) * (1 - u) + float(b[1].get(k, 0)) * u, self.warn)
                for k in keys if k != "shape"}

    def active(self):
        return bool(self.ctrl) or bool(self.fix)

    # ------------------------------------------------------------------
    def apply(self, t, body, hands, head_c, hR):
        if not self.ctrl and not self.fix:
            return body, hands, head_c, hR
        body, hands, head_c, hR = body.copy(), hands.copy(), head_c.copy(), hR.copy()
        up_w = np.array([0, 1.0, 0])
        lh, rh = body[I["l_hip"]], body[I["r_hip"]]
        pel = (lh + rh) / 2
        left = lh - rh; left[1] = 0; left = _norm(left)
        fwd = np.cross(left, up_w)
        orig = body.copy()
        orig_hands = hands.copy()

        def rotate_upper(R, pivot):
            nonlocal head_c, hR
            for k in UPPER:
                body[k] = pivot + R @ (body[k] - pivot)
            hands[:] = pivot + (hands - pivot) @ R.T
            head_c = pivot + R @ (head_c - pivot)
            hR = R @ hR

        # hips: move the whole upper body; legs solved later with feet planted
        if "hips" in self.ctrl:
            v = self._scalar("hips", t, "hips")
            off = -up_w * v.get("down", 0) + fwd * v.get("forward", 0) + left * v.get("left", 0)
            for k in UPPER + [I["r_hip"], I["l_hip"]]:
                body[k] = body[k] + off
            hands += off; head_c = head_c + off
            pel = pel + off
        # torso
        if "torso" in self.ctrl:
            v = self._scalar("torso", t, "torso")
            Rlean = _rot(fwd, -v.get("side", 0)) @ _rot(left, v.get("bend", 0))
            R = _rot(up_w, v.get("turn", 0)) @ Rlean
            rotate_upper(R, pel + up_w * 0.1)
            # arms keep hanging with gravity: undo the lean on each arm about its shoulder
            Rinv = _rot(up_w, v.get("turn", 0)) @ Rlean.T @ _rot(up_w, -v.get("turn", 0))
            for side, kh in (("r", 0), ("l", 1)):
                Sp = body[I[side + "_shoulder"]]
                for k in (side + "_elbow", side + "_wrist"):
                    body[I[k]] = Sp + Rinv @ (body[I[k]] - Sp)
                hands[kh] = Sp + (hands[kh] - Sp) @ Rinv.T
        # shoulders (shrug)
        if "shoulders" in self.ctrl:
            v = self._scalar("shoulders", t, "shoulders")
            du = up_w * v.get("up", 0)
            for k in ("r_shoulder", "r_elbow", "r_wrist", "l_shoulder", "l_elbow", "l_wrist"):
                body[I[k]] = body[I[k]] + du
            hands += du
        # torso frame after the torso layer
        neck = body[I["neck"]]
        up_t = _norm(neck - pel)
        left_t = body[I["l_shoulder"]] - body[I["r_shoulder"]]
        left_t = _norm(left_t - up_t * (left_t @ up_t))
        fwd_t = np.cross(left_t, up_t)
        # head
        if "head" in self.ctrl or self.fix.get("head_lock"):
            v = self._scalar("head", t, "head") if "head" in self.ctrl else {}
            R = _rot(up_t, v.get("turn", 0)) @ _rot(fwd_t, -v.get("tilt", 0)) @ _rot(left_t, v.get("nod", 0))
            k_lock = float(self.fix.get("head_lock", 0))
            if k_lock:   # bring the clip's own head turns mostly back to straight ahead
                hf = _norm(body[I["nose"]] - (body[I["r_ear"]] + body[I["l_ear"]]) / 2)
                yaw = math.degrees(math.atan2(float(hf @ left_t), float(hf @ fwd_t)))
                pitch = math.degrees(math.asin(max(-1.0, min(1.0, float(-(hf @ up_t))))))
                R = R @ _rot(left_t, -k_lock * (pitch - 4)) @ _rot(up_t, -k_lock * yaw)
            for k in FACE_IDX:
                body[k] = neck + R @ (body[k] - neck)
            head_c = neck + R @ (head_c - neck)
            hR = R @ hR
        # legs: feet planted (or moved) under the new hips
        for side in "lr":
            c = "leg_" + side
            H, K, A = body[I[side + "_hip"]], body[I[side + "_knee"]], body[I[side + "_ankle"]]
            L1 = float(np.linalg.norm(orig[I[side + "_knee"]] - orig[I[side + "_hip"]]))
            L2 = float(np.linalg.norm(orig[I[side + "_ankle"]] - orig[I[side + "_knee"]]))
            At = A.copy()
            if c in self.ctrl:
                a_, b_, u = self._span(c, t)
                w = a_[2] * (1 - u) + b_[2] * u
                out = left if side == "l" else -left
                floor = np.array([pel[0], 0.0, pel[2]])

                def foot(v, A=A, out=out, floor=floor):
                    if "at" in v:
                        f_, l_, u_ = (float(x) for x in v["at"])
                        return floor + fwd * f_ + left * l_ + up_w * u_
                    return A + (up_w * _clamp("leg", "lift", float(v.get("lift", 0)), self.warn)
                                + fwd * _clamp("leg", "forward", float(v.get("forward", 0)), self.warn)
                                + out * _clamp("leg", "out", float(v.get("out", 0)), self.warn))
                Fa, Fb = foot(a_[1]), foot(b_[1])
                Fc = self._curve(c, t, foot)
                F = Fa * (1 - u) + Fb * u if Fc is None else Fc
                if a_ is not b_ and a_[1] and Fc is not None:      # a foot sliding along the floor takes a step
                    d = math.hypot(*(Fb - Fa)[[0, 2]])
                    if d > 0.06 and Fa[1] < 0.2 and Fb[1] < 0.2:
                        s_ = (t - a_[0]) / max(1e-3, b_[0] - a_[0])
                        F = F + up_w * 4 * s_ * (1 - s_) * min(0.12, 0.35 * d)
                At = F * w + A * (1 - w)
            if c in self.ctrl or "hips" in self.ctrl:
                pole = H + fwd * 1.0 + (K - (H + A) / 2) * 0.5
                E, Wp, ok = ik2(H, At, L1, L2, pole)
                if not ok:
                    self.warn.add(f"{c}: foot target out of reach (hips too high or foot too far)")
                body[I[side + "_knee"]], body[I[side + "_ankle"]] = E, Wp
        # arms
        anchors = None
        for side in "lr":
            c = "arm_" + side
            if c not in self.ctrl and "hand_" + side not in self.ctrl:
                continue
            S = body[I[side + "_shoulder"]]
            E0, W0 = body[I[side + "_elbow"]], body[I[side + "_wrist"]]
            L1 = float(np.linalg.norm(orig[I[side + "_elbow"]] - orig[I[side + "_shoulder"]]))
            L2 = float(np.linalg.norm(orig[I[side + "_wrist"]] - orig[I[side + "_elbow"]]))
            out = left_t if side == "l" else -left_t
            k_hand = 0 if side == "r" else 1
            if c in self.ctrl:
                if anchors is None:
                    anchors = self._anchors(body, hands, head_c, hR, pel, up_t, left_t, fwd_t)
                a_, b_, u = self._span(c, t)
                tgt = lambda v: self._arm_target(v, side, S, L1, L2, up_t, left_t, fwd_t, out, anchors, pel, up_w, fwd, left)
                Wa, Ea = tgt(a_[1])
                Wb, Eb = tgt(b_[1])
                w = a_[2] * (1 - u) + b_[2] * u
                Wc = self._curve(c, t, lambda v: tgt(v)[0])
                Wt = (Wa * (1 - u) + Wb * u if Wc is None else Wc) * w + W0 * (1 - w)
                pole = (Ea * (1 - u) + Eb * u) * w + E0 * (1 - w)
                E, W, ok = ik2(S, Wt, L1, L2, pole)
                if not ok and w > 0.5:
                    self.warn.add(f"{c}: reach target is farther than her arm (moved as far as it goes)")
                # carry the hand with the forearm
                R = _align(W0 - E0, W - E)
                hands[k_hand] = W + (hands[k_hand] - W0) @ R.T
                body[I[side + "_elbow"]], body[I[side + "_wrist"]] = E, W
            hc = "hand_" + side
            if hc in self.ctrl:
                a_, b_, u = self._span(hc, t)
                ca = np.array(SHAPES[a_[1].get("shape", "relaxed")], float)
                cb = np.array(SHAPES[b_[1].get("shape", "relaxed")], float)
                w = a_[2] * (1 - u) + b_[2] * u
                curls = (ca * (1 - u) + cb * u) * w + np.ones(5) * (1 - w)
                h = hands[k_hand]
                wr = body[I[side + "_wrist"]]
                along = _norm(h[9] - h[0]); across = _norm(h[5] - h[17])
                hands[k_hand] = _hand_points(wr, wr + along, wr + across, side, curls=curls)
        return body, hands, head_c, hR

    # ------------------------------------------------------------------
    def _anchors(self, body, hands, head_c, hR, pel, up, left, fwd):
        g = lambda n: body[I[n]]
        nose = g("nose")
        A = {
            "head_top": head_c + up * 0.13, "forehead": head_c + fwd * 0.10 + up * 0.05, "face": nose + fwd * 0.03,
            "mouth": nose - up * 0.045 + fwd * 0.02, "chin": nose - up * 0.09 + fwd * 0.01,
            "ear_l": g("l_ear") + left * 0.03, "ear_r": g("r_ear") - left * 0.03, "neck": g("neck") + fwd * 0.06,
            "shoulder_l": g("l_shoulder") + up * 0.03, "shoulder_r": g("r_shoulder") + up * 0.03,
            "chest": g("neck") - up * 0.17 + fwd * 0.12, "chest_l": g("neck") - up * 0.17 + fwd * 0.11 + left * 0.09,
            "chest_r": g("neck") - up * 0.17 + fwd * 0.11 - left * 0.09, "belly": pel + up * 0.17 + fwd * 0.13,
            "hip_l": g("l_hip") + left * 0.09 + up * 0.09 + fwd * 0.0, "hip_r": g("r_hip") - left * 0.09 + up * 0.09,
            "pocket_l": g("l_hip") + left * 0.06 + fwd * 0.07 - up * 0.04, "pocket_r": g("r_hip") - left * 0.06 + fwd * 0.07 - up * 0.04,
            "back": pel + up * 0.3 - fwd * 0.12, "knee_l": g("l_knee") + fwd * 0.07, "knee_r": g("r_knee") + fwd * 0.07,
            "hand_l": g("l_wrist"), "hand_r": g("r_wrist"), "elbow_l": g("l_elbow") + fwd * 0.04, "elbow_r": g("r_elbow") + fwd * 0.04,
        }
        return A

    def _arm_target(self, v, side, S, L1, L2, up, left, fwd, out, anchors, pel, up_w, fwd_p, left_p):
        """Wrist target and elbow pole for one key's arm control."""
        if "at" in v:
            f_, l_, u_ = (float(x) for x in v["at"])
            Wt = np.array([pel[0], 0.0, pel[2]]) + fwd_p * f_ + left_p * l_ + up_w * u_
            # elbow: down and out, pushed back when the hand is in front of the body
            pole_dir = -up * 1.0 + out * 0.45 - fwd * 0.2
            if u_ > float(S[1]):
                pole_dir = -up * 0.5 + out * 0.9 - fwd * 0.1
            return Wt, S + _norm(pole_dir) * L1
        if "to" in v or ("forward" in v or "up" in v or "left" in v) and not ({"side", "front", "elbow"} & set(v)):
            off = fwd * float(v.get("forward", 0)) + up * float(v.get("up", 0)) + left * float(v.get("left", 0))
            if "to" in v:
                Wt = anchors[v["to"]] + off
            else:   # from the floor under her pelvis, her directions
                base = np.array([pel[0], 0.0, pel[2]])
                Wt = base + fwd_p * float(v.get("forward", 0)) + up_w * float(v.get("up", 0)) + left_p * float(v.get("left", 0))
            to = v.get("to", "")
            # elbows hang down and a little out; out wide for hands on hips, back for pockets
            pole_dir = -up * 1.0 + out * 0.35 - fwd * 0.15
            if to.startswith("hip"):
                pole_dir = out * 1.0 - fwd * 0.4
            elif to.startswith("pocket") or to == "back":
                pole_dir = -fwd * 0.8 + out * 0.4 - up * 0.3
            elif to in ("head_top", "forehead", "ear_l", "ear_r", "face", "mouth", "chin", "neck"):
                pole_dir = fwd * 1.0 + out * 0.6 - up * 0.4     # elbow forward and a little out, below the hand
            return Wt, S + _norm(pole_dir) * L1
        side_a = math.radians(_clamp("arm", "side", float(v.get("side", 8)), self.warn))
        front_a = _clamp("arm", "front", float(v.get("front", 4)), self.warn)
        elbow_a = _clamp("arm", "elbow", float(v.get("elbow", 10)), self.warn)
        d = _rot(fwd, math.degrees(side_a) * (1 if side == "l" else -1) * SIDE_SIGN) @ _rot(left, -front_a * FRONT_SIGN) @ (-up)
        d = _norm(d)
        E = S + d * L1
        b = fwd - d * (d @ fwd)
        if np.linalg.norm(b) < 0.3:
            b = up - d * (d @ up)
        b = _norm(b)
        tw = _clamp("arm", "twist", float(v.get("twist", 0)), self.warn)
        if tw:   # turn the elbow bend from forward toward up (or toward out if it already bends up)
            p = up - d * (d @ up) - b * (b @ up)
            if np.linalg.norm(p) < 0.3:
                p = out - d * (d @ out) - b * (b @ out)
            p = _norm(p)
            b = _norm(math.cos(math.radians(tw)) * b + math.sin(math.radians(tw)) * p)
        ea = math.radians(elbow_a)
        u = math.cos(ea) * d + math.sin(ea) * b
        return E + _norm(u) * L2, E
