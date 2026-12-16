"""Real motion capture -> OpenPose body + DWPose hand keypoints.

Reads BVH files (e.g. the CMU Graphics Lab database, free for commercial use:
"The data used in this project was obtained from mocap.cs.cmu.edu. The database
was created with funding from NSF EIA-0196217.") and turns each frame into the
same 18 body points the hand-made moves use, plus 21 points per hand.

CMU skeletons have no finger joints, only hand, index and thumb directions, so
the fingers are built from the real hand orientation with a relaxed, natural curl.
"""
import math
import re
import numpy as np


class Joint:
    def __init__(self, name, parent):
        self.name, self.parent = name, parent
        self.offset = np.zeros(3)
        self.channels = []
        self.end = None          # End Site offset, if any
        self.children = []


def _rot(axis, deg):
    a = math.radians(deg); c, s = math.cos(a), math.sin(a)
    if axis == "X":
        return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])
    if axis == "Y":
        return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


class BVH:
    def __init__(self, path):
        text = open(path).read()
        head, motion = text.split("MOTION", 1)
        self.joints, stack, cur, pending_end = [], [], None, False
        for line in head.splitlines():
            tok = line.split()
            if not tok:
                continue
            if tok[0] in ("ROOT", "JOINT"):
                j = Joint(tok[1], cur)
                if cur:
                    cur.children.append(j)
                self.joints.append(j)
                cur = j
            elif tok[0] == "End":
                pending_end = True
            elif tok[0] == "OFFSET":
                v = np.array([float(x) for x in tok[1:4]])
                if pending_end:
                    cur.end = v
                else:
                    cur.offset = v
            elif tok[0] == "CHANNELS":
                cur.channels = tok[2:]
            elif tok[0] == "}":
                if pending_end:
                    pending_end = False
                else:
                    cur = cur.parent
        self.by_name = {j.name: j for j in self.joints}
        m = re.search(r"Frames:\s*(\d+)", motion)
        ft = re.search(r"Frame Time:\s*([\d.eE+-]+)", motion)
        self.n = int(m.group(1))
        self.dt = float(ft.group(1))
        rows = motion.split(ft.group(0), 1)[1].split("\n")
        data = [list(map(float, r.split())) for r in rows if r.strip()]
        self.data = np.array(data[:self.n])
        self.fps = 1.0 / self.dt

    def fk(self, frame):
        """Global positions and rotation matrices of every joint for one frame."""
        row = self.data[frame]
        k = 0
        pos, rot = {}, {}
        for j in self.joints:
            R = np.eye(3)
            t = np.zeros(3)
            for ch in j.channels:
                v = row[k]; k += 1
                if ch.endswith("position"):
                    t["XYZ".index(ch[0])] = v
                else:
                    R = R @ _rot(ch[0], v)
            if j.parent is None:
                pos[j.name] = j.offset + t
                rot[j.name] = R
            else:
                pR = rot[j.parent.name]
                pos[j.name] = pos[j.parent.name] + pR @ j.offset
                rot[j.name] = pR @ R
        ends = {j.name: pos[j.name] + rot[j.name] @ j.end for j in self.joints if j.end is not None}
        return pos, rot, ends


# CMU / MotionBuilder joint names -> OpenPose body points
BODY_MAP = {"r_shoulder": "RightArm", "r_elbow": "RightForeArm", "r_wrist": "RightHand",
            "l_shoulder": "LeftArm", "l_elbow": "LeftForeArm", "l_wrist": "LeftHand",
            "r_hip": "RightUpLeg", "r_knee": "RightLeg", "r_ankle": "RightFoot",
            "l_hip": "LeftUpLeg", "l_knee": "LeftLeg", "l_ankle": "LeftFoot"}

FACE = {"nose": (0.0, -0.01, 0.10), "r_eye": (-0.032, 0.025, 0.085),
        "l_eye": (0.032, 0.025, 0.085), "r_ear": (-0.075, 0.0, 0.0),
        "l_ear": (0.075, 0.0, 0.0)}

NAMES = ["nose", "neck", "r_shoulder", "r_elbow", "r_wrist", "l_shoulder",
         "l_elbow", "l_wrist", "r_hip", "r_knee", "r_ankle", "l_hip", "l_knee",
         "l_ankle", "r_eye", "l_eye", "r_ear", "l_ear"]
# extra points after the 18 OpenPose ones (body arrays are (24, 3)): heel and toe tip of each foot, and two spine
# points (waist = lower back, chest = upper back between the shoulder blades) so the body can bend in two places
XNAMES = ["r_heel", "r_toe", "l_heel", "l_toe", "waist", "chest"]
ALL = NAMES + XNAMES

# finger layout: (spread across the palm, palm length to knuckle, segment lengths, curl per joint)
FINGERS = [(0.30, 0.088, (0.040, 0.024, 0.020), (14, 22, 14)),   # index
           (0.10, 0.092, (0.044, 0.027, 0.021), (18, 26, 16)),   # middle
           (-0.10, 0.086, (0.041, 0.025, 0.020), (22, 30, 18)),  # ring
           (-0.30, 0.076, (0.033, 0.019, 0.018), (26, 34, 20))]  # pinky
PALM_W = 0.075


def _hand_points(wrist, idx_end, thumb_end, side, curl=1.0, curls=None):
    """21 DWPose hand points (metres) from the wrist and the real index/thumb directions."""
    a = idx_end - wrist
    a = a / (np.linalg.norm(a) + 1e-9)
    t = thumb_end - wrist
    t = t - a * (t @ a)
    t = t / (np.linalg.norm(t) + 1e-9)
    n = np.cross(a, t) * (1 if side == "l" else -1)   # palm normal
    cth = curl if curls is None else float(curls[0])
    cf = [curl] * 4 if curls is None else [float(c) for c in curls[1:5]]
    pts = [wrist]
    # thumb: 4 points going out toward the thumb side and forward
    d = (0.55 * a + 0.75 * t); d /= np.linalg.norm(d)
    p = wrist + 0.020 * a + 0.018 * t
    pts.append(p)
    for L, c in ((0.040, 10), (0.032, 16), (0.026, 12)):
        ang = math.radians(c * cth)
        d = d * math.cos(ang) + n * math.sin(ang) * 0.6 + a * math.sin(ang) * 0.4
        d /= np.linalg.norm(d)
        p = p + L * d
        pts.append(p)
    for fi, (spread, palm, segs, fcurls) in enumerate(FINGERS):
        base = wrist + palm * a + spread * PALM_W * t
        pts.append(base)
        d = a + 0.08 * spread * t
        d /= np.linalg.norm(d)
        p = base
        for L, c in zip(segs, fcurls):
            ang = math.radians(c * cf[fi])
            d = d * math.cos(ang) + n * math.sin(ang)
            d /= np.linalg.norm(d)
            p = p + L * d
            pts.append(p)
    pts = np.array(pts)
    return wrist + (pts - wrist) * HAND_SCALE


HAND_SCALE = 0.85   # her hands are a bit smaller than the average actor's


class Baked:
    """A clip baked from Mesh2Motion (CC0) animations: the BVH interface (n, dt, fk) plus real finger points.
    path is '<file>.npz#<move>'; frame 0 is the rest pose, coordinates are Y up with the person facing +Z."""
    _files = {}
    top_frac = 0.94

    def __init__(self, path):
        import json, os
        fn, name = path.split("#", 1)
        if fn not in Baked._files:
            idx = json.load(open(os.path.join(os.path.dirname(fn), "moves.json")))
            Baked._files[fn] = (np.load(fn), idx)
        Z, idx = Baked._files[fn]
        meta = idx["moves"][name]
        self.P, self.Rh, self.H = Z[name + "/P"], Z[name + "/R"], Z[name + "/H"]
        self.names = idx["names"]
        self.n, self.dt = len(self.P), 1.0 / float(meta["fps"])
        self.fps = float(meta["fps"])
        self.R0inv = self.Rh[0].T

    def fk(self, frame):
        p = self.P[frame]
        pos = {n: p[i].astype(float) for i, n in enumerate(self.names)}
        rot = {"Head": (self.Rh[frame] @ self.R0inv).astype(float)}
        return pos, rot, {"Head": pos["HeadEnd"]}

    def hands(self, frame):
        return self.H[frame].astype(float)          # (2, 21, 3): right hand, left hand


class Clip:
    """A time window of a BVH file (or a baked Mesh2Motion clip), scaled to metres and turned to face the camera."""

    def __init__(self, path, start=0.0, duration=None, height=1.70, face_yaw=0.0,
                 travel=1.0, curl=1.0, mirror=False):
        self.b = Baked(path) if "#" in path else BVH(path)
        self.curl, self.mirror = curl, mirror
        total = (self.b.n - 2) * self.b.dt
        self.start = max(start, self.b.dt)       # frame 0 is the added T-pose
        self.duration = min(duration or total, total - self.start + self.b.dt)
        # scale from the T-pose: head end to the lower of the feet
        pos, _, ends = self.b.fk(0)
        top = ends.get("Head", pos["Head"])[1]
        bottom = min(pos["LeftToeBase"][1], pos["RightToeBase"][1])
        self.s = height * getattr(self.b, "top_frac", 0.93) / (top - bottom)      # head end sits a little under the crown
        self.floor = bottom
        # heading during the window: hips -> facing direction from the hip line
        f0 = self._frame(self.start)
        p0, _, _ = self.b.fk(f0)
        across = p0["LeftUpLeg"] - p0["RightUpLeg"]        # her right -> left
        fwd = np.cross(across, np.array([0, 1.0, 0]))       # points where she faces
        heading = math.degrees(math.atan2(fwd[0], fwd[2]))
        self.R = _rot("Y", face_yaw - heading)
        self.root0 = p0["Hips"].copy()
        self.travel = travel

    def _frame(self, t):
        return int(min(self.b.n - 1, max(1, round(t / self.b.dt))))

    def points(self, t):
        """Body (24,3): the 18 OpenPose points then XNAMES; hands (2,21,3); metres, world axes as in rig.py."""
        fr = self._frame(self.start + t)
        pos, rot, ends = self.b.fk(fr)
        root = pos["Hips"]
        shift = self.root0 + self.travel * (root - self.root0)
        shift[1] = self.floor

        # subtract the travelled-away part of the root, then turn and scale to metres
        def W(p, _root=root):
            off = np.array([_root[0] - shift[0], 0.0, _root[2] - shift[2]])
            q = self.R @ (p - off - np.array([self.root0[0], self.floor, self.root0[2]])) * self.s
            if self.mirror:
                q[0] = -q[0]
            return q

        body = {}
        for k, v in BODY_MAP.items():
            body[k] = W(pos[v])
        body["neck"] = (body["r_shoulder"] + body["l_shoulder"]) / 2
        # feet: toe tip from the clip, heel under and behind the ankle (along the shin)
        for side, name in (("r", "Right"), ("l", "Left")):
            A, K = body[side + "_ankle"], body[side + "_knee"]
            tip = pos.get(name + "ToeEnd")
            tip = W(tip) if tip is not None else W(ends[name + "ToeBase"]) if name + "ToeBase" in ends else W(pos[name + "ToeBase"])
            shin = K - A; shin /= (np.linalg.norm(shin) + 1e-9)
            f = tip - A; f = f - shin * (f @ shin); f /= (np.linalg.norm(f) + 1e-9)
            body[side + "_toe"] = tip
            body[side + "_heel"] = A - shin * 0.065 - f * 0.05
        # spine: the clip's own spine curve (hips -> spine joints -> neck), sampled at 35 % and 72 % of its length
        line = [(body["r_hip"] + body["l_hip"]) / 2] + [W(pos[j]) for j in ("Spine", "Spine1", "Chest") if j in pos] + [body["neck"]]
        seg = [float(np.linalg.norm(q - p_)) for p_, q in zip(line, line[1:])]
        tot = sum(seg) + 1e-9
        for nm, frac in (("waist", 0.35), ("chest", 0.72)):
            d = frac * tot
            for p_, q, L in zip(line, line[1:], seg):
                if d <= L or q is line[-1]:
                    body[nm] = p_ + (q - p_) * min(1.0, d / max(L, 1e-9))
                    break
                d -= L
        hR = self.R @ rot["Head"]
        head_c = (W(pos["Head"]) + W(ends.get("Head", pos["Head"]))) / 2
        for k, off in FACE.items():
            body[k] = head_c + hR @ (np.array(off) * 1.0)
        hands = []
        if hasattr(self.b, "hands"):        # real fingers
            hands = [np.array([W(p) for p in h]) for h in self.b.hands(fr)]
        for side, name in (() if hands else (("r", "Right"), ("l", "Left"))):
            wrist = W(pos[name + "Hand"])
            idx = W(ends[name + "HandIndex1"])
            th = W(ends[name[0] + "Thumb"])
            hands.append(_hand_points(wrist, idx, th, side, self.curl))
        if self.mirror:   # mirroring swaps her left and right
            for a, b in (("r_shoulder", "l_shoulder"), ("r_elbow", "l_elbow"), ("r_wrist", "l_wrist"),
                         ("r_hip", "l_hip"), ("r_knee", "l_knee"), ("r_ankle", "l_ankle"),
                         ("r_heel", "l_heel"), ("r_toe", "l_toe"),
                         ("r_eye", "l_eye"), ("r_ear", "l_ear")):
                body[a], body[b] = body[b], body[a]
            hands = hands[::-1]
        return np.array([body[n] for n in ALL]), np.array(hands), head_c, hR
