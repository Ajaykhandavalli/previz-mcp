"""Draw OpenPose/DWPose-style body skeletons with Pillow (same colours and limb order)."""
import math
from PIL import Image, ImageDraw

LIMBS = [(1, 2), (1, 5), (2, 3), (3, 4), (5, 6), (6, 7), (1, 8), (8, 9), (9, 10),
         (1, 11), (11, 12), (12, 13), (1, 0), (0, 14), (14, 16), (0, 15), (15, 17)]
COLORS = [(255, 0, 0), (255, 85, 0), (255, 170, 0), (255, 255, 0), (170, 255, 0),
          (85, 255, 0), (0, 255, 0), (0, 255, 85), (0, 255, 170), (0, 255, 255),
          (0, 170, 255), (0, 85, 255), (0, 0, 255), (85, 0, 255), (170, 0, 255),
          (255, 0, 255), (255, 0, 170), (255, 0, 85)]


def _ellipse(cx, cy, half_len, half_w, angle_deg, steps=36):
    a = math.radians(angle_deg); ca, sa = math.cos(a), math.sin(a)
    pts = []
    for i in range(steps):
        t = 2 * math.pi * i / steps
        ex, ey = half_len * math.cos(t), half_w * math.sin(t)
        pts.append((cx + ex * ca - ey * sa, cy + ex * sa + ey * ca))
    return pts


def draw_pose(xy, visible, size, background=None, alpha=1.0):
    """xy: (18,2) pixels, visible: 18 bools. Returns an RGB image."""
    W, H = size
    stick = max(4, round(4 * W / 512))
    img = Image.new("RGB", size, (0, 0, 0))
    d = ImageDraw.Draw(img)
    for i, (a, b) in enumerate(LIMBS):
        if not (visible[a] and visible[b]):
            continue
        (x1, y1), (x2, y2) = xy[a], xy[b]
        length = math.hypot(x2 - x1, y2 - y1)
        ang = math.degrees(math.atan2(y2 - y1, x2 - x1))
        col = tuple(int(c * 0.6) for c in COLORS[i])
        d.polygon(_ellipse((x1 + x2) / 2, (y1 + y2) / 2, length / 2, stick, ang), fill=col)
    for i in range(18):
        if visible[i]:
            x, y = xy[i]
            d.ellipse([x - stick, y - stick, x + stick, y + stick], fill=COLORS[i])
    if background is not None:
        bg = background.convert("RGB").resize(size)
        mask = img.convert("L").point(lambda v: 255 if v > 0 else 0)
        bg.paste(Image.blend(bg, img, alpha), (0, 0), mask)
        return bg
    return img


HAND_EDGES = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8), (0, 9), (9, 10),
              (10, 11), (11, 12), (0, 13), (13, 14), (14, 15), (15, 16), (0, 17), (17, 18),
              (18, 19), (19, 20)]


def draw_hands(img, hands_xy, hands_vis):
    """DWPose-style hands: rainbow bones, blue joints. hands_xy (2,21,2)."""
    import colorsys
    W = img.size[0]
    lw = max(2, round(2 * W / 512))
    r = max(2, round(3 * W / 512))
    d = ImageDraw.Draw(img)
    for xy, vis in zip(hands_xy, hands_vis):
        if not vis:
            continue
        for i, (a, b) in enumerate(HAND_EDGES):
            c = tuple(int(v * 255) for v in colorsys.hsv_to_rgb(i / len(HAND_EDGES), 1.0, 1.0))
            d.line([tuple(xy[a]), tuple(xy[b])], fill=c, width=lw)
        for x, y in xy:
            d.ellipse([x - r, y - r, x + r, y + r], fill=(0, 0, 255))
    return img
