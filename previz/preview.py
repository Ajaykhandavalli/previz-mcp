"""Fast stick-figure preview of one move (no Blender): front and side views, a GIF and a text report.

The text report is for LLMs that can't see images: where each hand is (nearest body anchor and
distance), head and torso angles, hip height, and any limits the rig had to apply.
"""
import math
import os

import numpy as np
from PIL import Image, ImageDraw

from .bvh import Clip, NAMES
from . import library, rig

LIMBS = [("neck", "r_shoulder"), ("neck", "l_shoulder"), ("r_shoulder", "r_elbow"), ("r_elbow", "r_wrist"),
         ("l_shoulder", "l_elbow"), ("l_elbow", "l_wrist"), ("neck", "r_hip"), ("neck", "l_hip"), ("r_hip", "l_hip"),
         ("r_hip", "r_knee"), ("r_knee", "r_ankle"), ("l_hip", "l_knee"), ("l_knee", "l_ankle"), ("neck", "nose")]
I = rig.I
RIGHT = (230, 80, 60); LEFT = (60, 140, 230); MID = (200, 200, 200)


class Mover:
    """One move with its layers, in her own frame (facing +z, y up), no world placement."""

    def __init__(self, m, height=1.70):
        m = {"move": m} if isinstance(m, str) else dict(m)
        name = m.get("move", "stand")
        meta = library.get(name)
        if meta is None:
            raise ValueError(f"unknown move '{name}'")
        self.meta = meta
        self.speed = float(m.get("speed", meta.get("speed", 1.0)))
        self.loop = bool(m.get("loop", meta.get("loop", False)))
        self.reverse = bool(m.get("reverse", meta.get("reverse", False)))
        self.clip = Clip(library.path(name), start=meta["start"] + float(m.get("skip", 0)), duration=meta.get("duration"),
                         height=height, travel=float(m.get("travel", 1.0 if meta["travel"] else 0.25)), mirror=bool(m.get("mirror", False)))
        keys = rig.expand(list(meta.get("layers", [])) + list(m.get("layers", [])))
        self.rig = rig.Rig(keys, fix=meta.get("fix"))
        self.keys = keys
        self.length = float(m.get("duration") or max(self.clip.duration / self.speed, (keys[-1]["t"] + 0.5) if keys else 0))

    def base_time(self, t):
        tl = max(0.0, t) * self.speed
        d = self.clip.duration - 0.01
        if self.loop and tl > d:
            k, r = divmod(tl, d)
            tl = r if int(k) % 2 == 0 else d - r       # ping-pong
        tl = min(tl, d)
        return d - tl if self.reverse else tl

    def points(self, t):
        body, hands, head_c, hR = self.clip.points(self.base_time(t))
        return self.rig.apply(t, body, hands, head_c, hR)


def _view(img, box, body, hands, axis, scale, floor_y):
    x0, y0, w, h = box
    d = ImageDraw.Draw(img)
    cx = x0 + w / 2
    hip = (body[I["r_hip"]] + body[I["l_hip"]]) / 2
    def P(p):
        hz = (p[0] - hip[0]) if axis == "front" else (p[2] - hip[2])
        return (cx + hz * scale, y0 + h - 12 - (p[1] - floor_y) * scale)
    d.line([(x0 + 6, y0 + h - 12), (x0 + w - 6, y0 + h - 12)], fill=(90, 90, 90), width=2)
    for a, b in LIMBS:
        col = RIGHT if a.startswith("r_") or b.startswith("r_") else LEFT if a.startswith("l_") or b.startswith("l_") else MID
        d.line([P(body[I[a]]), P(body[I[b]])], fill=col, width=4)
    for k, hh in enumerate(hands):
        col = RIGHT if k == 0 else LEFT
        for j in (4, 8, 12, 16, 20):
            d.line([P(hh[0]), P(hh[j])], fill=col, width=1)
    nx, ny = P(body[I["nose"]])
    hc = P((body[I["r_ear"]] + body[I["l_ear"]]) / 2)
    r = 0.11 * scale
    d.ellipse([hc[0] - r, hc[1] - r * 1.15, hc[0] + r, hc[1] + r * 1.15], outline=MID, width=3)
    d.ellipse([nx - 3, ny - 3, nx + 3, ny + 3], fill=(255, 220, 0))


def _frame(mv, t, cell=220):
    body, hands, _, _ = mv.points(t)
    img = Image.new("RGB", (cell * 2, int(cell * 1.4)), (24, 24, 28))
    scale = cell * 1.25 / 2.0
    top = float(max(body[:, 1].max(), hands[..., 1].max()))
    if top > 2.1:                       # in the air: zoom out so the whole body stays in the picture
        scale = (cell * 1.4 - 30) / (top + 0.1)
    _view(img, (0, 0, cell, int(cell * 1.4)), body, hands, "front", scale, 0.0)
    _view(img, (cell, 0, cell, int(cell * 1.4)), body, hands, "side", scale, 0.0)
    d = ImageDraw.Draw(img)
    d.text((6, 4), f"{t:.1f}s front", fill=(220, 220, 220))
    d.text((cell + 6, 4), "side (facing right)", fill=(220, 220, 220))
    return img


def report(mv, times):
    out = []
    for t in times:
        body, hands, head_c, hR = mv.points(t)
        pel = (body[I["l_hip"]] + body[I["r_hip"]]) / 2
        up = rig._norm(body[I["neck"]] - pel)
        left = body[I["l_shoulder"]] - body[I["r_shoulder"]]; left = rig._norm(left - up * (left @ up))
        fwd = np.cross(left, up)
        A = mv.rig._anchors(body, hands, head_c, hR, pel, up, left, fwd)
        row = {"t": round(t, 2), "hip_height_m": round(float(pel[1]), 2),
               "lowest_foot_m": round(float(min(body[I["l_ankle"]][1], body[I["r_ankle"]][1])) - 0.05, 2),
               "body_from_upright_deg": round(math.degrees(math.acos(max(-1.0, min(1.0, float(up[1])))))),}
        for side, k in (("right_hand", "r_wrist"), ("left_hand", "l_wrist")):
            w = body[I[k]]
            best = min(((n, float(np.linalg.norm(w - p))) for n, p in A.items()
                        if not n.startswith(("hand_", "elbow_" + k[0]))), key=lambda x: x[1])
            rel = w - np.array([pel[0], 0, pel[2]])
            row[side] = f"{best[1] * 100:.0f} cm from {best[0]}; height {w[1]:.2f} m, {float(rel @ fwd) * 100:.0f} cm in front"
        lh, rh = body[I["l_hip"]], body[I["r_hip"]]
        lp = lh - rh; lp[1] = 0; lp = rig._norm(lp)
        fp = np.cross(lp, np.array([0, 1.0, 0]))
        row["torso_lean_forward_deg"] = round(math.degrees(math.atan2(float(up @ fp), float(up[1]))))
        hf = rig._norm(body[I["nose"]] - (body[I["r_ear"]] + body[I["l_ear"]]) / 2)
        row["head"] = (f"turned {math.degrees(math.atan2(float(hf @ lp), float(hf @ fp))):.0f} deg to her left, "
                       f"{math.degrees(math.asin(max(-1.0, min(1.0, float(-hf[1]))))):.0f} deg down")
        out.append(row)
    return out


def preview(m, out_dir, height=1.70, samples=8, fps=12):
    os.makedirs(out_dir, exist_ok=True)
    mv = Mover(m, height)
    L = max(0.5, mv.length)
    times = [round(L * k / (samples - 1), 2) for k in range(samples)]
    key_times = sorted({round(float(k["t"]), 2) for k in mv.keys})
    frames = [_frame(mv, t) for t in times]
    cols = 4
    rows = math.ceil(len(frames) / cols)
    W, H = frames[0].size
    sheet = Image.new("RGB", (W * cols, H * rows), (24, 24, 28))
    for k, f in enumerate(frames):
        sheet.paste(f, ((k % cols) * W, (k // cols) * H))
    sheet.save(os.path.join(out_dir, "move_sheet.png"))
    n = max(2, int(L * fps))
    gif = [_frame(mv, L * k / (n - 1), cell=180) for k in range(n)]
    gif[0].save(os.path.join(out_dir, "move.gif"), save_all=True, append_images=gif[1:], duration=int(1000 / fps), loop=0)
    rep = dict(length_s=round(L, 2), move=m.get("move") if isinstance(m, dict) else m,
               at_keys=report(mv, key_times or times[::3]), warnings=sorted(mv.rig.warn),
               files=["move_sheet.png", "move.gif"])
    return rep
