"""A catalog of about 1,000 grey-box props and 250 sets, built from code (no asset files).

Props are parametric low-poly shapes: each archetype (sofa, car, tree, ...) has a builder that makes boxes,
cylinders and spheres, and a list of variants (sizes and styles). A prop's local frame: x right, y depth,
z up, origin on the floor at its centre, front facing -y (towards the default camera).

Sets are room shells or outdoor grounds with catalog props placed by a template; each template has variants
(small, large, busy, minimal, flipped). Everything here is pure Python, so the director, the API and the
tests can search and place props without Blender; scene.py turns them into meshes.
"""
import math
import re

# ---------------------------------------------------------------- mesh builder


class M:
    """Collects vertices and faces of simple parts."""

    def __init__(self):
        self.v, self.f = [], []

    def _add(self, verts, faces, rot=(0, 0, 0), at=(0, 0, 0)):
        rx, ry, rz = (math.radians(a) for a in rot)
        out = []
        for x, y, z in verts:
            if rx:
                y, z = y * math.cos(rx) - z * math.sin(rx), y * math.sin(rx) + z * math.cos(rx)
            if ry:
                x, z = x * math.cos(ry) + z * math.sin(ry), -x * math.sin(ry) + z * math.cos(ry)
            if rz:
                x, y = x * math.cos(rz) - y * math.sin(rz), x * math.sin(rz) + y * math.cos(rz)
            out.append((x + at[0], y + at[1], z + at[2]))
        k = len(self.v)
        self.v += out
        self.f += [tuple(i + k for i in fc) for fc in faces]
        return self

    def box(self, x, y, z, w, d, h, rot=(0, 0, 0)):
        """Box centred at (x, y, z), size w (x) d (y) h (z), rotated (deg about x, y, z) around its centre."""
        a, b, c = w / 2, d / 2, h / 2
        vs = [(-a, -b, -c), (a, -b, -c), (a, b, -c), (-a, b, -c), (-a, -b, c), (a, -b, c), (a, b, c), (-a, b, c)]
        fs = [(0, 3, 2, 1), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)]
        return self._add(vs, fs, rot, (x, y, z))

    def slab(self, x, y, z0, w, d, h, rot=(0, 0, 0)):
        """Box standing on height z0."""
        return self.box(x, y, z0 + h / 2, w, d, h, rot)

    def cyl(self, x, y, z, r, h, r2=None, n=10, rot=(0, 0, 0)):
        """Cylinder (or cone with top radius r2) centred at (x, y, z), axis z before rotation."""
        r2 = r if r2 is None else r2
        vs = []
        for k in range(n):
            t = 2 * math.pi * k / n
            vs.append((r * math.cos(t), r * math.sin(t), -h / 2))
        for k in range(n):
            t = 2 * math.pi * k / n
            vs.append((r2 * math.cos(t), r2 * math.sin(t), h / 2))
        fs = [tuple(range(n - 1, -1, -1)), tuple(range(n, 2 * n))]
        fs += [(k, (k + 1) % n, n + (k + 1) % n, n + k) for k in range(n)]
        if r2 < 1e-4:
            fs = [fs[0]] + [(k, (k + 1) % n, n + k) for k in range(n)]
        return self._add(vs, fs, rot, (x, y, z))

    def post(self, x, y, z0, r, h, n=8):
        """Upright cylinder standing on height z0."""
        return self.cyl(x, y, z0 + h / 2, r, h, n=n)

    def sph(self, x, y, z, r, sz=1.0, n=8, rings=5):
        """Low-poly sphere (sz squashes it in z)."""
        vs = [(0, 0, -r * sz)]
        for i in range(1, rings):
            ph = -math.pi / 2 + math.pi * i / rings
            for k in range(n):
                t = 2 * math.pi * k / n
                vs.append((r * math.cos(ph) * math.cos(t), r * math.cos(ph) * math.sin(t), r * sz * math.sin(ph)))
        vs.append((0, 0, r * sz))
        fs = [(0, 1 + (k + 1) % n, 1 + k) for k in range(n)]
        for i in range(rings - 2):
            a0, b0 = 1 + i * n, 1 + (i + 1) * n
            fs += [(a0 + k, a0 + (k + 1) % n, b0 + (k + 1) % n, b0 + k) for k in range(n)]
        top, last = len(vs) - 1, 1 + (rings - 2) * n
        fs += [(last + k, last + (k + 1) % n, top) for k in range(n)]
        return self._add(vs, fs, (0, 0, 0), (x, y, z))

    def wheel(self, x, y, z, r, w, axis="x", n=10):
        return self.cyl(x, y, z, r, w, n=n, rot=(0, 90, 0) if axis == "x" else (90, 0, 0))

    def legs4(self, w, d, h, t=0.04, inset=0.04, round_=False):
        for sx in (-1, 1):
            for sy in (-1, 1):
                px, py = sx * (w / 2 - inset - t / 2), sy * (d / 2 - inset - t / 2)
                if round_:
                    self.post(px, py, 0, t / 2, h)
                else:
                    self.slab(px, py, 0, t, t, h)
        return self


# ---------------------------------------------------------------- archetype builders
# Each builder gets a params dict p (with defaults filled) and draws into M.

def b_chair(m, p):
    w, d, sh, bh = p["w"], p["d"], p["seat"], p["back"]
    m.legs4(w, d, sh - 0.04, t=0.035, round_=p.get("round"))
    m.slab(0, 0, sh - 0.04, w, d, 0.05)
    if bh:
        m.slab(0, d / 2 - 0.03, sh, w, 0.04, bh, rot=(-p.get("tilt", 6), 0, 0))
    if p.get("arms"):
        for sx in (-1, 1):
            m.slab(sx * (w / 2 - 0.03), 0, sh, 0.05, d * 0.9, 0.22)


def b_office_chair(m, p):
    w, sh = p["w"], p["seat"]
    for k in range(5):
        a = 2 * math.pi * k / 5
        m.box(0.2 * math.cos(a), 0.2 * math.sin(a), 0.06, 0.44, 0.05, 0.04, rot=(0, 0, math.degrees(a)))
        m.sph(0.36 * math.cos(a), 0.36 * math.sin(a), 0.03, 0.03)
    m.post(0, 0, 0.06, 0.03, sh - 0.12)
    m.slab(0, 0, sh - 0.08, w, w, 0.09)
    m.slab(0, w / 2 - 0.02, sh + 0.05, w * 0.92, 0.07, p["back"], rot=(-8, 0, 0))
    if p.get("arms"):
        for sx in (-1, 1):
            m.slab(sx * (w / 2 + 0.02), 0, sh + 0.15, 0.06, w * 0.6, 0.04)
            m.slab(sx * (w / 2 + 0.02), 0, sh, 0.03, 0.03, 0.16)


def b_stool(m, p):
    h, r = p["h"], p["r"]
    if p.get("legs", 4) == 1:
        m.cyl(0, 0, 0.02, r * 1.1, 0.04, n=12)
        m.post(0, 0, 0.04, 0.03, h - 0.08)
    else:
        for k in range(p.get("legs", 4)):
            a = 2 * math.pi * (k + 0.5) / p.get("legs", 4)
            m.cyl(r * 0.8 * math.cos(a), r * 0.8 * math.sin(a), h / 2, 0.018, h, n=6,
                  rot=(math.degrees(math.sin(a)) * -0.1, math.degrees(math.cos(a)) * 0.1, 0))
        m.cyl(0, 0, h * 0.35, r * 0.85, 0.02, n=12)
    m.cyl(0, 0, h - 0.025, r, 0.05, n=14)
    if p.get("back"):
        m.slab(0, r - 0.02, h, r * 1.6, 0.04, p["back"])


def b_sofa(m, p):
    w, d, seats = p["w"], p["d"], p["seats"]
    m.slab(0, 0.05, 0.08, w, d - 0.1, 0.32)
    cw = (w - 0.4) / seats
    for k in range(seats):
        m.slab(-w / 2 + 0.2 + cw * (k + 0.5), -0.05, 0.4, cw - 0.02, d - 0.35, 0.12)
        m.slab(-w / 2 + 0.2 + cw * (k + 0.5), d / 2 - 0.16, 0.4, cw - 0.03, 0.2, p["back"], rot=(-10, 0, 0))
    m.slab(0, d / 2 - 0.08, 0.08, w, 0.16, 0.32 + p["back"] * 0.6)
    for sx in (-1, 1):
        m.slab(sx * (w / 2 - 0.1), 0, 0.08, 0.2, d, p.get("armh", 0.62) - 0.08)
    for sx in (-1, 1):
        for sy in (-1, 1):
            m.post(sx * (w / 2 - 0.08), sy * (d / 2 - 0.08), 0, 0.025, 0.08)
    if p.get("chaise"):
        m.slab(-w / 2 + 0.45, -d / 2 - 0.4, 0.08, 0.9, 0.8, 0.44)


def b_armchair(m, p):
    b_sofa(m, dict(p, seats=1))


def b_bench(m, p):
    w, d, h = p["w"], p["d"], p["h"]
    if p.get("slats"):
        for k in range(4):
            m.slab(0, -d / 2 + d * (k + 0.5) / 4, h - 0.04, w, d / 4 - 0.02, 0.04)
    else:
        m.slab(0, 0, h - 0.05, w, d, 0.05)
    for sx in (-1, 1):
        m.slab(sx * (w / 2 - 0.12), 0, 0, 0.06, d * 0.9, h - 0.05)
    if p.get("back"):
        for k in range(3):
            m.slab(0, d / 2 - 0.02, h + 0.08 + k * 0.13, w, 0.03, 0.09, rot=(-12, 0, 0))
        for sx in (-1, 1):
            m.slab(sx * (w / 2 - 0.12), d / 2 - 0.02, h, 0.05, 0.04, 0.45)


def b_table(m, p):
    w, d, h = p["w"], p["d"], p["h"]
    if p.get("round"):
        m.cyl(0, 0, h - 0.02, w / 2, 0.04, n=18)
        if p.get("pedestal", True):
            m.post(0, 0, 0.03, 0.05, h - 0.05)
            m.cyl(0, 0, 0.015, w * 0.25, 0.03, n=12)
        else:
            for k in range(3):
                a = 2 * math.pi * k / 3
                m.post(w * 0.33 * math.cos(a), w * 0.33 * math.sin(a), 0, 0.02, h - 0.04)
    else:
        m.slab(0, 0, h - 0.04, w, d, 0.04)
        m.legs4(w, d, h - 0.04, t=p.get("leg", 0.05), round_=p.get("round_legs"))
        if p.get("shelf"):
            m.slab(0, 0, 0.12, w - 0.1, d - 0.1, 0.025)


def b_desk(m, p):
    w, d, h = p["w"], p["d"], p["h"]
    m.slab(0, 0, h - 0.035, w, d, 0.035)
    m.slab(-w / 2 + 0.22, 0, 0, 0.42, d - 0.04, h - 0.035)  # drawer pedestal
    for k in range(3):
        m.slab(-w / 2 + 0.22, -d / 2 + 0.005, 0.06 + k * (h - 0.1) / 3, 0.38, 0.01, (h - 0.1) / 3 - 0.02)
    m.slab(w / 2 - 0.03, 0, 0, 0.04, d - 0.04, h - 0.035)
    if p.get("l_shape"):
        m.slab(w / 2 - 0.3, -d / 2 - 0.45, h - 0.035, 0.6, 0.9, 0.035)
        m.slab(w / 2 - 0.3, -d / 2 - 0.85, 0, 0.56, 0.04, h - 0.035)
    m.slab(0, d / 2 - 0.02, 0.15, w - 0.5, 0.02, h - 0.3)


def b_counter(m, p):
    w, d, h = p["w"], p["d"], p["h"]
    m.slab(0, 0, 0.1, w, d - 0.05, h - 0.14)
    m.slab(0, 0.02, 0, w - 0.04, d - 0.12, 0.1)
    m.slab(0, -0.03, h - 0.04, w + 0.04, d + 0.04, 0.04)
    if p.get("doors", True):
        n = max(1, int(round(w / 0.5)))
        for k in range(n):
            m.slab(-w / 2 + w * (k + 0.5) / n, -d / 2 + 0.02, 0.14, w / n - 0.02, 0.02, h - 0.24)
    if p.get("sink"):
        m.box(0, 0, h - 0.06, 0.5, 0.38, 0.06)
        m.post(0, d / 2 - 0.08, h, 0.015, 0.25)
        m.box(0, d / 2 - 0.16, h + 0.24, 0.03, 0.17, 0.03)
    if p.get("hob"):
        for sx in (-0.15, 0.15):
            for sy in (-0.12, 0.12):
                m.cyl(sx, sy, h + 0.005, 0.08, 0.01, n=12)
    if p.get("overhang"):
        m.slab(0, -d / 2 - 0.15, h - 0.04, w + 0.04, 0.32, 0.04)


def b_wall_cabinet(m, p):
    w, d, h, z0 = p["w"], p["d"], p["h"], p.get("z0", 1.45)
    m.slab(0, 0, z0, w, d, h)
    n = max(1, int(round(w / 0.5)))
    for k in range(n):
        m.slab(-w / 2 + w * (k + 0.5) / n, -d / 2, z0 + 0.02, w / n - 0.02, 0.02, h - 0.04)


def b_shelf(m, p):
    w, d, h, n = p["w"], p["d"], p["h"], p["shelves"]
    for sx in (-1, 1):
        m.slab(sx * (w / 2 - 0.01), 0, 0, 0.02, d, h)
    if p.get("back", True):
        m.slab(0, d / 2 - 0.005, 0, w, 0.01, h)
    for k in range(n + 1):
        m.slab(0, 0, k * (h - 0.02) / n, w - 0.02, d, 0.02)
    if p.get("books"):
        for k in range(n):
            z0 = k * (h - 0.02) / n + 0.02
            sp = (h - 0.02) / n
            x = -w / 2 + 0.04
            i = 0
            while x < w / 2 - 0.12:
                bw = 0.03 + 0.02 * ((i * 7) % 3)
                bh = min(sp - 0.05, 0.18 + 0.05 * ((i * 5) % 3))
                m.slab(x + bw / 2, 0, z0, bw - 0.004, d * 0.8, bh)
                x += bw
                i += 1
                if i % 9 == 8:
                    x += 0.1


def b_rack(m, p):
    """Open metal shelving / shop shelving (no back)."""
    b_shelf(m, dict(p, back=p.get("back", False)))
    if p.get("goods"):
        w, d, h, n = p["w"], p["d"], p["h"], p["shelves"]
        for k in range(n):
            z0 = k * (h - 0.02) / n + 0.02
            for j in range(int(w / 0.25)):
                m.slab(-w / 2 + 0.14 + j * 0.25, 0, z0, 0.2, d * 0.7, min(0.25, (h / n) - 0.08) * (0.6 + 0.4 * ((j * 3 + k) % 3) / 2))


def b_wardrobe(m, p):
    w, d, h = p["w"], p["d"], p["h"]
    m.slab(0, 0, 0.08, w, d, h - 0.08)
    m.slab(0, 0.03, 0, w - 0.06, d - 0.06, 0.08)
    n = p.get("doors", 2)
    for k in range(n):
        x = -w / 2 + w * (k + 0.5) / n
        m.slab(x, -d / 2 - 0.005, 0.1, w / n - 0.01, 0.01, h - 0.14)
        m.slab(x + (0.15 if k % 2 == 0 else -0.15) * (w / n) / 0.5 * 0.4, -d / 2 - 0.02, h * 0.5, 0.02, 0.02, 0.18)


def b_drawers(m, p):
    w, d, h = p["w"], p["d"], p["h"]
    m.slab(0, 0, 0.06, w, d, h - 0.06)
    m.legs4(w, d, 0.06, t=0.04)
    n = p.get("rows", 3)
    for k in range(n):
        z = 0.08 + k * (h - 0.1) / n
        m.slab(0, -d / 2 - 0.005, z, w - 0.04, 0.01, (h - 0.1) / n - 0.02)
        m.box(0, -d / 2 - 0.02, z + (h - 0.1) / n / 2, w * 0.25, 0.02, 0.02)
    if p.get("lamp"):
        m.cyl(0.1, 0.05, h + 0.08, 0.06, 0.16, n=8)
        m.cyl(0.1, 0.05, h + 0.27, 0.15, 0.2, r2=0.1, n=10)


def b_bed(m, p):
    w, l = p["w"], p["l"]
    h = p.get("h", 0.5)
    m.slab(0, 0, 0.08, w, l, 0.2)
    m.slab(0, -0.02, 0.28, w - 0.04, l - 0.06, h - 0.28)
    for sx in (-1, 1):
        for sy in (-1, 1):
            m.slab(sx * (w / 2 - 0.04), sy * (l / 2 - 0.04), 0, 0.06, 0.06, 0.08)
    m.slab(0, l / 2 + 0.03, 0, w + 0.06, 0.06, h + p.get("head", 0.5))
    if p.get("foot"):
        m.slab(0, -l / 2 - 0.03, 0, w + 0.06, 0.06, h + 0.12)
    pw = (w - 0.2) / (2 if w > 1.2 else 1)
    for k in range(2 if w > 1.2 else 1):
        m.box(-w / 2 + 0.1 + pw * (k + 0.5), l / 2 - 0.25, h + 0.06, pw - 0.06, 0.35, 0.12)
    m.slab(0, -0.25, h - 0.01, w - 0.02, l * 0.55, 0.05)
    if p.get("bunk"):
        for sx in (-1, 1):
            for sy in (-1, 1):
                m.slab(sx * (w / 2 + 0.02), sy * (l / 2 + 0.02), 0, 0.06, 0.06, 1.8)
        m.slab(0, 0, 1.15, w, l, 0.2)
        m.slab(0, 0, 1.35, w - 0.04, l - 0.06, 0.15)
        for k in range(5):
            m.box(w / 2 + 0.05, -l / 2 + 0.3, 0.3 + k * 0.3, 0.04, 0.35, 0.03)
    if p.get("rails"):
        for sx in (-1, 1):
            m.slab(sx * (w / 2 + 0.02), -0.2, h, 0.03, l * 0.5, 0.3)
        m.slab(0, l / 2 + 0.03, 0, w + 0.06, 0.06, h + 0.5)
        for sx in (-1, 1):
            for sy in (-1, 1):
                m.sph(sx * (w / 2 - 0.05), sy * (l / 2 - 0.05), 0.06, 0.06)


def b_box(m, p):
    w, d, h = p["w"], p["d"], p["h"]
    m.slab(0, 0, 0, w, d, h)
    if p.get("lid"):
        m.slab(0, 0, h, w + 0.02, d + 0.02, 0.03)
    if p.get("slats"):
        for k in range(1, 3):
            m.slab(0, -d / 2 - 0.005, h * k / 3 - 0.02, w, 0.01, 0.04)


def b_stack(m, p):
    """Stack or pile of boxes/crates/sacks."""
    w, d, h, nx, nz = p["w"], p["d"], p["h"], p["nx"], p["nz"]
    for k in range(nz):
        cnt = max(1, nx - k)
        for j in range(cnt):
            x = (j - (cnt - 1) / 2) * w * 1.02 + (0.03 if k % 2 else 0)
            if p.get("round"):
                m.cyl(x, 0, k * h + h / 2, w / 2, h, n=12)
            else:
                m.slab(x, 0, k * h, w, d, h, rot=(0, 0, (j * 7 + k * 3) % 5 - 2))


def b_cylinder_obj(m, p):
    """Barrel, bin, pot, drum, tank."""
    r, h = p["r"], p["h"]
    m.cyl(0, 0, h / 2, r, h, r2=p.get("r2"), n=p.get("n", 14))
    for z in p.get("rings", []):
        m.cyl(0, 0, z * h, r + 0.01, 0.03, n=p.get("n", 14))
    if p.get("lid"):
        m.cyl(0, 0, h + 0.02, (p.get("r2") or r) + 0.01, 0.04, n=p.get("n", 14))
    if p.get("plant"):
        m.sph(0, 0, h + p["plant"] * 0.6, p["plant"] * 0.6, sz=1.2, n=8)
    if p.get("bush"):
        for k in range(5):
            a = 2 * math.pi * k / 5
            m.sph(r * 0.5 * math.cos(a), r * 0.5 * math.sin(a), h + p["bush"] * 0.5, p["bush"] * 0.5, n=7)
    if p.get("stem"):
        m.post(0, 0, h, 0.03, p["stem"])
        m.sph(0, 0, h + p["stem"] + p.get("crown", 0.4) * 0.7, p.get("crown", 0.4), sz=1.1, n=9)


def b_lamp(m, p):
    h = p["h"]
    kind = p.get("kind", "floor")
    if kind == "floor":
        m.cyl(0, 0, 0.015, 0.16, 0.03, n=12)
        m.post(0, 0, 0.03, 0.015, h - 0.3)
        m.cyl(0, 0, h - 0.15, p.get("shade", 0.22), 0.3, r2=p.get("shade", 0.22) * 0.65, n=12)
    elif kind == "arc":
        m.cyl(0, 0, 0.03, 0.2, 0.06, n=12)
        for k in range(8):
            a = math.pi / 2 * k / 7
            m.cyl(0.9 * (1 - math.cos(a)), 0, 0.06 + h * 0.9 * math.sin(a) + 0.1, 0.015, 0.3, n=6, rot=(0, math.degrees(a), 0))
        m.cyl(0.9, 0, h - 0.1, 0.2, 0.18, r2=0.06, n=12)
    elif kind == "desk":
        m.cyl(0, 0, 0.01, 0.08, 0.02, n=10)
        m.cyl(0, 0, 0.18, 0.012, 0.34, n=6, rot=(10, 0, 0))
        m.cyl(0, -0.08, 0.36, 0.06, 0.12, r2=0.02, n=10, rot=(60, 0, 0))
    elif kind == "table":
        m.cyl(0, 0, h * 0.3, 0.08, h * 0.6, r2=0.05, n=10)
        m.cyl(0, 0, h - 0.12, 0.17, 0.24, r2=0.11, n=12)
    elif kind == "pendant":
        m.post(0, 0, h, 0.005, 3.0 - h)
        m.cyl(0, 0, h, 0.25, 0.22, r2=0.05, n=14)
    elif kind == "chandelier":
        m.post(0, 0, h + 0.3, 0.01, 3.2 - h - 0.3)
        m.sph(0, 0, h + 0.2, 0.08)
        for k in range(p.get("arms", 6)):
            a = 2 * math.pi * k / p.get("arms", 6)
            m.box(0.25 * math.cos(a), 0.25 * math.sin(a), h + 0.15, 0.5, 0.02, 0.02, rot=(0, 0, math.degrees(a)))
            m.cyl(0.5 * math.cos(a), 0.5 * math.sin(a), h + 0.22, 0.05, 0.12, r2=0.03, n=8)
    elif kind == "street":
        m.cyl(0, 0, 0.3, 0.12, 0.6, r2=0.08, n=10)
        m.post(0, 0, 0.6, 0.06, h - 0.6)
        if p.get("double"):
            for sx in (-1, 1):
                m.box(sx * 0.4, 0, h - 0.05, 0.8, 0.06, 0.06)
                m.cyl(sx * 0.8, 0, h - 0.15, 0.2, 0.22, r2=0.08, n=10)
        elif p.get("modern"):
            m.box(0.6, 0, h, 1.2, 0.08, 0.06)
            m.box(1.15, 0, h - 0.05, 0.45, 0.2, 0.08)
        else:
            m.cyl(0, 0, h + 0.22, 0.2, 0.45, r2=0.12, n=8)
            m.cyl(0, 0, h + 0.5, 0.05, 0.12, r2=0.0, n=8)


def b_tv(m, p):
    w, h = p["w"], p["w"] * 9 / 16
    z = p.get("z", 0.0)
    if p.get("stand", True) and z == 0:
        m.slab(0, 0, 0, w * 0.35, 0.22, 0.02)
        m.slab(0, 0.02, 0.02, 0.06, 0.04, 0.08)
        z = 0.1
    m.slab(0, 0, z, w, 0.05, h)


def b_screen(m, p):
    """Monitor, laptop, whiteboard, projector screen, sign board."""
    k = p.get("kind")
    if k == "monitor":
        w = p["w"]
        m.slab(0, 0.05, 0, 0.22, 0.18, 0.015)
        m.slab(0, 0.06, 0.015, 0.04, 0.03, 0.12)
        m.slab(0, 0.04, 0.1, w, 0.03, w * 0.58)
    elif k == "laptop":
        m.slab(0, 0, 0, 0.34, 0.24, 0.018)
        m.slab(0, 0.12, 0.01, 0.34, 0.01, 0.22, rot=(-15, 0, 0))
    elif k == "board":
        w, h = p["w"], p["h"]
        if p.get("stand"):
            for sx in (-1, 1):
                m.slab(sx * w / 2, 0, 0, 0.04, 0.5, 0.04)
                m.slab(sx * w / 2, 0, 0, 0.04, 0.04, p["z"] + h)
            m.slab(0, 0, p["z"], w, 0.03, h)
        else:
            m.slab(0, 0, p["z"], w, 0.03, h)
            m.slab(0, -0.04, p["z"] - 0.03, w, 0.08, 0.03)
    elif k == "projector":
        w = p["w"]
        m.slab(0, 0, 0, 0.6, 0.6, 0.03)
        m.post(0, 0, 0.03, 0.02, w * 0.6 + 0.6)
        m.slab(0, 0.02, 0.8, w, 0.01, w * 0.6)
        m.box(0, 0.02, w * 0.6 + 0.8, w + 0.06, 0.06, 0.06)


def b_appliance(m, p):
    """Fridge, washing machine, oven, vending machine, ATM, arcade cabinet, server rack."""
    w, d, h = p["w"], p["d"], p["h"]
    m.slab(0, 0, 0.02, w, d, h - 0.02)
    k = p.get("kind")
    if k == "fridge":
        m.slab(0, -d / 2 - 0.01, h * 0.62, w - 0.02, 0.02, h * 0.36)
        m.slab(0, -d / 2 - 0.01, 0.05, w - 0.02, 0.02, h * 0.56)
        m.slab(w / 2 - 0.06, -d / 2 - 0.04, h * 0.66, 0.02, 0.03, 0.3)
        m.slab(w / 2 - 0.06, -d / 2 - 0.04, h * 0.25, 0.02, 0.03, 0.3)
    elif k == "washer":
        m.cyl(0, -d / 2 - 0.02, h * 0.45, w * 0.32, 0.04, n=16, rot=(90, 0, 0))
        m.slab(0, -d / 2 - 0.01, h - 0.12, w - 0.04, 0.02, 0.1)
    elif k == "oven":
        m.slab(0, -d / 2 - 0.01, 0.1, w - 0.06, 0.02, h * 0.55)
        m.box(0, -d / 2 - 0.04, h * 0.7, w - 0.15, 0.03, 0.02)
        for sx in (-0.15, 0.15):
            for sy in (-0.12, 0.12):
                m.cyl(sx * w / 0.6, sy, h + 0.005, 0.07, 0.01, n=12)
    elif k == "vending":
        m.slab(-w * 0.12, -d / 2 - 0.01, h * 0.25, w * 0.66, 0.02, h * 0.65)
        m.slab(w * 0.36, -d / 2 - 0.01, h * 0.5, w * 0.16, 0.02, h * 0.25)
        m.slab(0, -d / 2 - 0.02, 0.12, w * 0.6, 0.03, 0.15)
    elif k == "atm":
        m.slab(0, -d / 2 - 0.15, h * 0.55, w - 0.06, 0.3, 0.05, rot=(15, 0, 0))
        m.slab(0, -d / 2 - 0.01, h * 0.65, w * 0.6, 0.02, h * 0.22)
    elif k == "arcade":
        m.slab(0, -d / 2 - 0.12, h * 0.48, w, 0.3, 0.06, rot=(12, 0, 0))
        m.slab(0, -d / 2 + 0.05, h * 0.58, w - 0.08, 0.02, h * 0.28, rot=(-15, 0, 0))
        m.slab(0, 0, h, w, d, 0.12)
    elif k == "server":
        for j in range(int(h / 0.18)):
            m.slab(0, -d / 2 - 0.01, 0.1 + j * 0.18, w - 0.06, 0.02, 0.14)
    elif k == "dishwasher":
        m.slab(0, -d / 2 - 0.01, 0.08, w - 0.02, 0.02, h - 0.16)
        m.box(0, -d / 2 - 0.04, h - 0.12, w - 0.2, 0.02, 0.02)
    elif k == "microwave":
        m.slab(-w * 0.12, -d / 2 - 0.005, 0.04, w * 0.66, 0.01, h - 0.08)
    elif k == "cooler":
        m.cyl(0, 0, h + 0.17, 0.14, 0.34, n=12)
        m.box(0, -d / 2 - 0.02, h * 0.75, 0.06, 0.04, 0.04)
    elif k == "jukebox":
        m.cyl(0, 0, h, w / 2, d, n=16, rot=(90, 0, 0))
    elif k == "safe":
        m.cyl(0.05, -d / 2 - 0.02, h * 0.55, 0.07, 0.03, n=12, rot=(90, 0, 0))
        m.box(-w * 0.25, -d / 2 - 0.03, h * 0.55, 0.03, 0.04, 0.2)


def b_toilet(m, p):
    k = p.get("kind", "toilet")
    if k == "toilet":
        m.cyl(0, -0.05, 0.2, 0.17, 0.4, r2=0.2, n=12)
        m.cyl(0, -0.08, 0.41, 0.21, 0.04, n=14)
        m.slab(0, 0.2, 0.4, 0.38, 0.18, 0.38)
    elif k == "sink":
        m.post(0, 0.05, 0, 0.08, 0.75)
        m.box(0, 0, 0.82, 0.55, 0.42, 0.14)
        m.post(0, 0.17, 0.89, 0.015, 0.15)
    elif k == "bathtub":
        w, l = p.get("w", 0.75), p.get("l", 1.7)
        m.slab(0, 0, 0, w, l, 0.55)
        m.slab(0, 0, 0.55, w + 0.04, l + 0.04, 0.04)
        if p.get("feet"):
            for sx in (-1, 1):
                for sy in (-1, 1):
                    m.sph(sx * (w / 2 - 0.08), sy * (l / 2 - 0.12), 0.04, 0.05)
    elif k == "shower":
        s = p.get("w", 0.9)
        m.slab(0, 0, 0, s, s, 0.08)
        for sx in (-1, 1):
            m.slab(sx * s / 2, 0, 0.08, 0.02, s, 1.95)
        m.slab(0, s / 2, 0.08, s, 0.02, 1.95)
        m.slab(0, -s / 2, 0.08, s * 0.5, 0.01, 1.9)
        m.post(0, s / 2 - 0.05, 0.08, 0.012, 1.9)
        m.cyl(0, s / 2 - 0.2, 1.98, 0.1, 0.02, n=10)
    elif k == "urinal":
        m.slab(0, 0.1, 0.45, 0.4, 0.3, 0.6)
    elif k == "vanity":
        b_counter(m, dict(w=p.get("w", 1.2), d=0.5, h=0.85, sink=True))
        m.slab(0, 0.24, 1.1, p.get("w", 1.2) * 0.8, 0.02, 0.8)


def b_car(m, p):
    """Vehicles: sedan, hatchback, suv, pickup, van, bus, truck, sports car, police/taxi (sedan + roof box)."""
    l, w, h = p["l"], p["w"], p["h"]
    cab0, cab1 = p.get("cab", (-0.25, 0.3))   # cabin start/end as a fraction of length (+ is forward = -y)
    r = p.get("wr", 0.33)
    body_h = p.get("body", h * 0.5)
    # car points along y; front is -y (towards the default camera)
    m.slab(0, 0, r * 0.6, w, l, body_h)
    m.slab(0, -l * (cab0 + cab1) / 2, r * 0.6 + body_h, w - 0.12, l * (cab1 - cab0), h - r * 0.6 - body_h)
    if p.get("bed"):   # pickup: open bed behind the cab
        for sx in (-1, 1):
            m.slab(sx * (w / 2 - 0.03), l * 0.25, r * 0.6 + body_h, 0.06, l * 0.45, 0.3)
    for sy in (-1, 1):
        for sx in (-1, 1):
            m.wheel(sx * (w / 2 - 0.08), sy * l * p.get("axle", 0.32), r, r, 0.22, axis="x")
    if p.get("roof"):
        m.slab(0, -l * (cab0 + cab1) / 2, h, 0.5, 0.25, 0.12)
    for sx in (-1, 1):   # headlights
        m.box(sx * (w / 2 - 0.2), -l / 2 - 0.01, r * 0.6 + body_h * 0.7, 0.25, 0.02, 0.1)


def b_bike(m, p):
    k = p.get("kind", "bicycle")
    r = p.get("r", 0.34)
    m.wheel(0, -0.52, r, r, 0.05, axis="x", n=14)
    m.wheel(0, 0.52, r, r, 0.05, axis="x", n=14)
    if k == "bicycle":
        m.box(0, 0, r + 0.25, 0.04, 0.75, 0.04, rot=(-10, 0, 0))
        m.box(0, 0.2, r + 0.1, 0.04, 0.04, 0.55, rot=(20, 0, 0))
        m.box(0, -0.42, r + 0.2, 0.04, 0.04, 0.55, rot=(-15, 0, 0))
        m.box(0, -0.48, r + 0.5, 0.55, 0.04, 0.04)
        m.box(0, 0.25, r + 0.42, 0.12, 0.25, 0.05)
    else:   # scooter / motorbike
        m.slab(0, 0, r - 0.05, 0.3, 1.0, p.get("bodyh", 0.35))
        m.slab(0, 0.15, r + p.get("bodyh", 0.35) - 0.05, 0.28, 0.55, 0.12)
        m.box(0, -0.48, r + 0.45, 0.06, 0.06, 0.8, rot=(-20, 0, 0))
        m.box(0, -0.6, r + 0.85, 0.65, 0.05, 0.05)
        if p.get("tank"):
            m.slab(0, -0.12, r + p.get("bodyh", 0.35), 0.3, 0.4, 0.2)


def b_tree(m, p):
    h, crown = p["h"], p["crown"]
    k = p.get("kind", "round")
    m.cyl(0, 0, h * 0.25, p.get("trunk", 0.12), h * 0.5, r2=p.get("trunk", 0.12) * 0.7, n=8)
    if k == "round":
        m.sph(0, 0, h * 0.5 + crown * 0.8, crown, sz=1.0, n=9)
        m.sph(crown * 0.5, crown * 0.2, h * 0.5 + crown * 0.5, crown * 0.6, n=8)
        m.sph(-crown * 0.45, -crown * 0.25, h * 0.5 + crown * 0.6, crown * 0.6, n=8)
    elif k == "conifer":
        for j in range(3):
            m.cyl(0, 0, h * 0.35 + j * h * 0.2 + h * 0.15, crown * (1 - j * 0.28), h * 0.32, r2=0.0, n=10)
    elif k == "palm":
        m.cyl(0, 0, h * 0.5, p.get("trunk", 0.12), h, r2=p.get("trunk", 0.12) * 0.6, n=8, rot=(4, 0, 0))
        for j in range(7):
            a = 360 * j / 7
            m.box(0, 0, h, crown * 1.6, 0.25, 0.03, rot=(0, -25, a))
    elif k == "dead":
        m.cyl(0, 0, h * 0.5, p.get("trunk", 0.12), h, r2=0.03, n=7)
        for j in range(5):
            m.cyl(0, 0, h * (0.45 + j * 0.1), 0.03, crown, r2=0.01, n=5, rot=(0, 50 - j * 5, j * 72))
    elif k == "birch":
        m.cyl(0, 0, h * 0.5, p.get("trunk", 0.1), h, r2=0.05, n=8)
        m.sph(0, 0, h * 0.75, crown, sz=1.6, n=8)


def b_rock(m, p):
    s = p["s"]
    m.sph(0, 0, s * 0.35, s * 0.6, sz=0.65, n=7, rings=4)
    if p.get("cluster"):
        m.sph(s * 0.6, s * 0.2, s * 0.2, s * 0.35, sz=0.7, n=6, rings=4)
        m.sph(-s * 0.5, -s * 0.3, s * 0.15, s * 0.3, sz=0.7, n=6, rings=4)


def b_bush(m, p):
    s = p["s"]
    for k in range(p.get("n", 4)):
        a = 2 * math.pi * k / p.get("n", 4)
        m.sph(s * 0.4 * math.cos(a), s * 0.4 * math.sin(a) * p.get("long", 1), s * 0.45, s * 0.5, sz=0.9, n=7)
    if p.get("hedge"):
        m.slab(0, 0, 0, p["hedge"], s, s * 1.1)


def b_structure(m, p):
    k = p["kind"]
    if k == "wall":
        m.slab(0, 0, 0, p["w"], p.get("t", 0.15), p["h"])
    elif k == "door_wall":
        w, h, dw = p["w"], p["h"], p.get("dw", 0.9)
        for sx in (-1, 1):
            m.slab(sx * (w / 2 + dw / 2) / 2, 0, 0, (w - dw) / 2, 0.15, h)
        m.slab(0, 0, 2.1, dw, 0.15, h - 2.1)
        if p.get("door"):
            m.slab(-dw / 2 + 0.03, -0.35, 0, 0.04, 0.85, 2.05, rot=(0, 0, 0))
    elif k == "window_wall":
        w, h = p["w"], p["h"]
        ww, wz, wh = p.get("ww", 1.2), p.get("wz", 0.9), p.get("wh", 1.2)
        wx = max(-w / 2 + ww / 2 + 0.1, min(w / 2 - ww / 2 - 0.1, p.get("wx", 0.0)))   # window centre along the wall
        a, b = wx - ww / 2, wx + ww / 2
        m.slab((-w / 2 + a) / 2, 0, 0, a + w / 2, 0.15, h)
        m.slab((b + w / 2) / 2, 0, 0, w / 2 - b, 0.15, h)
        m.slab(wx, 0, 0, ww, 0.15, wz)
        m.slab(wx, 0, wz + wh, ww, 0.15, h - wz - wh)
        m.slab(wx, 0, wz + wh / 2 - 0.02, ww, 0.05, 0.04)
        m.slab(wx, 0, wz, 0.04, 0.05, wh)
    elif k == "stairs":
        n, w, rise, run = p["n"], p["w"], p.get("rise", 0.18), p.get("run", 0.28)
        for j in range(n):
            m.slab(0, j * run, 0, w, run, (j + 1) * rise)
        if p.get("rail"):
            for sx in (-1, 1):
                m.box(sx * w / 2, n * run / 2, n * rise / 2 + 0.9, 0.04, n * run * 1.1, 0.04,
                      rot=(math.degrees(math.atan2(rise, run)), 0, 0))
    elif k == "ramp":
        w, l, h = p["w"], p["l"], p["h"]
        a = math.degrees(math.atan2(h, l))
        m.box(0, 0, h / 2, w, math.hypot(l, h), 0.05, rot=(a, 0, 0))
        m.slab(0, l / 2, 0, w, 0.05, h)
    elif k == "platform":
        w, d, h = p["w"], p["d"], p["h"]
        m.slab(0, 0, 0, w, d, h)
        if p.get("steps"):
            for j in range(int(h / 0.18)):
                m.slab(0, -d / 2 - 0.15 - j * 0.28, 0, 1.2, 0.28, h - (j + 1) * 0.18)
    elif k == "column":
        h, r = p["h"], p["r"]
        if p.get("square"):
            m.slab(0, 0, 0, r * 2, r * 2, h)
        else:
            m.cyl(0, 0, 0.1, r * 1.3, 0.2, n=12)
            m.post(0, 0, 0.2, r, h - 0.4, n=12)
            m.slab(0, 0, h - 0.2, r * 2.8, r * 2.8, 0.2)
    elif k == "arch":
        w, h = p["w"], p["h"]
        for sx in (-1, 1):
            m.slab(sx * w / 2, 0, 0, 0.4, 0.5, h)
        for j in range(9):
            a = math.pi * j / 8
            m.box(-w / 2 * math.cos(a), 0, h + w / 2 * math.sin(a) * 0.8, 0.5, 0.5, 0.35, rot=(0, -math.degrees(a) + 90, 0))
    elif k == "fence":
        w, h = p["w"], p["h"]
        n = max(2, int(w / p.get("gap", 0.15)))
        if p.get("style") == "picket":
            for j in range(n):
                m.slab(-w / 2 + w * (j + 0.5) / n, 0, 0, 0.08, 0.02, h)
            for z in (0.25, h - 0.2):
                m.slab(0, 0.02, z, w, 0.02, 0.07)
        elif p.get("style") == "rail":
            for j in range(int(w / 2) + 1):
                m.slab(-w / 2 + j * w / max(1, int(w / 2)), 0, 0, 0.1, 0.1, h)
            for z in (h * 0.4, h * 0.85):
                m.slab(0, 0, z, w, 0.05, 0.1)
        elif p.get("style") == "chain":
            for j in range(int(w / 2.5) + 1):
                m.post(-w / 2 + j * w / max(1, int(w / 2.5)), 0, 0, 0.03, h)
            m.slab(0, 0, 0.05, w, 0.01, h - 0.1)
        else:
            m.slab(0, 0, 0, w, 0.05, h)
            for j in range(int(w / 1.8) + 1):
                m.slab(-w / 2 + j * w / max(1, int(w / 1.8)), 0.04, 0, 0.09, 0.09, h + 0.05)
    elif k == "railing":
        w, h = p["w"], p.get("h", 1.0)
        m.slab(0, 0, h - 0.05, w, 0.06, 0.05)
        for j in range(int(w / 0.12) + 1):
            m.slab(-w / 2 + j * 0.12, 0, 0, 0.02, 0.02, h - 0.05)
    elif k == "barrier":
        w = p["w"]
        if p.get("jersey"):
            m.slab(0, 0, 0, w, 0.6, 0.3)
            m.slab(0, 0, 0.3, w, 0.25, 0.5)
        else:
            for sx in (-1, 1):
                m.slab(sx * (w / 2 - 0.1), 0, 0, 0.06, 0.6, 0.06)
                m.slab(sx * (w / 2 - 0.1), 0, 0, 0.06, 0.06, 1.0)
            m.slab(0, 0, 0.8, w, 0.04, 0.2)
    elif k == "container":
        l, w, h = p["l"], 2.44, 2.6
        m.slab(0, 0, 0, w, l, h)
        for j in range(int(l / 0.3)):
            m.slab(-w / 2 - 0.01, -l / 2 + 0.15 + j * 0.3, 0.05, 0.02, 0.1, h - 0.1)
    elif k == "scaffold":
        w, d, h = p["w"], p["d"], p["h"]
        for sx in (-1, 1):
            for sy in (-1, 1):
                m.post(sx * w / 2, sy * d / 2, 0, 0.025, h)
        for z in range(1, int(h / 2) + 1):
            m.slab(0, 0, z * 2.0, w, d, 0.05)
            m.box(0, -d / 2, z * 2.0 - 1, w * 1.2, 0.03, 0.03, rot=(0, 40, 0))
    elif k == "ladder":
        h = p["h"]
        for sx in (-1, 1):
            m.box(sx * 0.22, 0, h / 2, 0.04, 0.06, h, rot=(15, 0, 0))
        for j in range(int(h / 0.3)):
            z = 0.25 + j * 0.3
            m.box(0, -z * math.tan(math.radians(15)) + h / 2 * math.tan(math.radians(15)), z, 0.44, 0.04, 0.03)
    elif k == "gate":
        w, h = p["w"], p["h"]
        for sx in (-1, 1):
            m.slab(sx * (w / 2 + 0.15), 0, 0, 0.3, 0.3, h + 0.2)
        for j in range(int(w / 0.12)):
            m.slab(-w / 2 + 0.06 + j * 0.12, 0, 0, 0.03, 0.03, h)
        for z in (0.2, h - 0.1):
            m.slab(0, 0, z, w, 0.05, 0.06)
    elif k == "pillar_box":
        m.slab(0, 0, 0, p["w"], p["w"], p["h"])


def b_building(m, p):
    """House, shed, shop front, kiosk, tent, gazebo, bus shelter, phone booth, tower."""
    k = p["kind"]
    w, d, h = p["w"], p["d"], p["h"]
    if k == "house":
        m.slab(0, 0, 0, w, d, h)
        roof = p.get("roof", 1.5)
        for sx in (-1, 1):
            a = math.degrees(math.atan2(roof, w / 2))
            m.box(sx * w / 4, 0, h + roof / 2, math.hypot(w / 2, roof) + 0.1, d + 0.4, 0.12, rot=(0, sx * a, 0))
        m.slab(0, -d / 2 - 0.02, 0, 1.0, 0.04, 2.1)
        for sx in (-1, 1):
            m.slab(sx * w / 3, -d / 2 - 0.02, 1.0, 1.0, 0.04, 1.1)
        if p.get("floors", 1) > 1:
            for sx in (-1, 1):
                m.slab(sx * w / 3, -d / 2 - 0.02, h - 1.6, 1.0, 0.04, 1.1)
    elif k == "flat":    # flat-roof building block / facade
        m.slab(0, 0, 0, w, d, h)
        nf, nw = max(1, int(h / 3)), max(1, int(w / 2))
        for f in range(nf):
            for j in range(nw):
                if f == 0 and j == nw // 2:
                    m.slab(-w / 2 + w * (j + 0.5) / nw, -d / 2 - 0.02, 0, 1.2, 0.04, 2.3)
                else:
                    m.slab(-w / 2 + w * (j + 0.5) / nw, -d / 2 - 0.02, f * 3 + 0.9, 1.0, 0.04, 1.4)
        m.slab(0, 0, h, w + 0.1, d + 0.1, 0.3)
    elif k == "shopfront":
        m.slab(0, 0, 0, w, d, h)
        m.slab(0, -d / 2 - 0.02, 0.4, w * 0.7, 0.04, 2.0)
        m.slab(0, -d / 2 - 0.5, 2.6, w, 1.0, 0.06, rot=(-15, 0, 0))
        m.slab(0, -d / 2 - 0.05, 2.75, w * 0.8, 0.1, 0.5)
    elif k == "shed":
        m.slab(0, 0, 0, w, d, h)
        m.box(0, 0, h + 0.25, w + 0.3, d + 0.3, 0.1, rot=(8, 0, 0))
        m.slab(0, -d / 2 - 0.02, 0, 0.9, 0.04, 1.9)
    elif k == "kiosk":
        m.slab(0, 0, 0, w, d, 1.0)
        for sx in (-1, 1):
            for sy in (-1, 1):
                m.post(sx * (w / 2 - 0.05), sy * (d / 2 - 0.05), 1.0, 0.04, h - 1.0)
        m.slab(0, 0, h, w + 0.6, d + 0.6, 0.12)
        m.slab(0, -d / 2, h - 0.5, w, 0.05, 0.45)
    elif k == "tent":
        a = math.degrees(math.atan2(h, w / 2))
        for sx in (-1, 1):
            m.box(sx * w / 4, 0, h / 2, math.hypot(w / 2, h), d, 0.03, rot=(0, -sx * a, 0))
        m.slab(0, d / 2, 0, w * 0.2, 0.02, h * 0.3)
    elif k == "gazebo":
        for j in range(6):
            a = 2 * math.pi * j / 6
            m.post(w / 2 * math.cos(a), w / 2 * math.sin(a), 0, 0.06, h)
        m.slab(0, 0, 0, w + 0.3, w + 0.3, 0.15)
        m.cyl(0, 0, h + 0.5, w / 2 + 0.4, 1.0, r2=0.05, n=6)
    elif k == "shelter":
        m.slab(0, 0.6, 0, w, 0.05, h)
        for sx in (-1, 1):
            m.slab(sx * w / 2, 0.2, 0, 0.05, 0.85, h)
        m.slab(0, 0.15, h, w + 0.2, 1.4, 0.08)
        m.slab(0, 0.4, 0.45, w * 0.7, 0.35, 0.05)
    elif k == "booth":
        m.slab(0, 0, 0, w, d, h)
        m.slab(0, -d / 2 - 0.01, 0.2, w - 0.15, 0.02, h - 0.5)
        m.slab(0, 0, h, w + 0.06, d + 0.06, 0.12)
    elif k == "tower":
        m.slab(0, 0, 0, w, d, h)
        for f in range(int(h / 3.5)):
            m.slab(0, 0, f * 3.5 + 3.2, w + 0.3, d + 0.3, 0.12)
    elif k == "garage":
        m.slab(0, 0, 0, w, d, h)
        m.slab(0, -d / 2 - 0.02, 0, w * 0.8, 0.04, h * 0.75)
        for j in range(6):
            m.slab(0, -d / 2 - 0.04, 0.1 + j * h * 0.12, w * 0.78, 0.02, 0.03)


def b_sport(m, p):
    k = p["kind"]
    if k == "hoop":
        m.slab(0, 0.8, 0, 0.8, 0.8, 0.1)
        m.post(0, 0.8, 0.1, 0.08, 3.0)
        m.box(0, 0.4, 3.0, 0.08, 0.8, 0.08)
        m.slab(0, 0.0, 2.9, 1.8, 0.05, 1.05)
        m.cyl(0, -0.25, 3.05, 0.23, 0.02, n=14)
        m.cyl(0, -0.25, 2.85, 0.2, 0.38, r2=0.12, n=10)
    elif k == "goal":
        w, h = p["w"], p["h"]
        for sx in (-1, 1):
            m.post(sx * w / 2, 0, 0, 0.06, h)
            m.box(sx * w / 2, h * 0.5, h / 2, 0.04, h, 0.04, rot=(45, 0, 0))
        m.box(0, 0, h, w, 0.12, 0.12)
        m.box(0, h * 0.5, h * 0.5, w, 0.02, h * 1.4, rot=(45, 0, 0))
    elif k == "net":
        w, h = p["w"], p["h"]
        for sx in (-1, 1):
            m.post(sx * w / 2, 0, 0, 0.04, h + 0.1)
        m.slab(0, 0, h * 0.1, w, 0.01, h * 0.9)
    elif k == "pingpong":
        m.slab(0, 0, 0.73, 1.525, 2.74, 0.03)
        m.legs4(1.4, 2.5, 0.73, t=0.06)
        m.slab(0, 0, 0.76, 1.7, 0.01, 0.15)
    elif k == "pool":
        m.slab(0, 0, 0.6, 1.4, 2.6, 0.2)
        m.slab(0, 0, 0.8, 1.5, 2.7, 0.06)
        m.legs4(1.3, 2.4, 0.6, t=0.15)
    elif k == "ring":
        s = p.get("w", 5.5)
        m.slab(0, 0, 0, s, s, 1.0)
        for sx in (-1, 1):
            for sy in (-1, 1):
                m.post(sx * (s / 2 - 0.1), sy * (s / 2 - 0.1), 1.0, 0.06, 1.4)
        for z in (1.4, 1.8, 2.2):
            for r in (0, 90, 180, 270):
                ca, sa = math.cos(math.radians(r)), math.sin(math.radians(r))
                m.box(ca * (s / 2 - 0.1), sa * (s / 2 - 0.1), z, 0.04 + abs(sa) * (s - 0.2), 0.04 + abs(ca) * (s - 0.2), 0.04)
    elif k == "bag":
        m.post(0, 0, 0, 0.01, 2.4)
        m.cyl(0, 0, 1.15, 0.18, 1.1, n=12)
        m.box(0, 0.4, 2.45, 0.08, 0.9, 0.08)
    elif k == "bench_press":
        m.slab(0, 0.1, 0.35, 0.3, 1.2, 0.1)
        m.legs4(0.3, 1.2, 0.35, t=0.05)
        for sx in (-1, 1):
            m.post(sx * 0.45, -0.35, 0, 0.03, 1.0)
        m.cyl(0, -0.35, 1.0, 0.015, 1.8, n=6, rot=(0, 90, 0))
        for sx in (-1, 1):
            m.cyl(sx * 0.75, -0.35, 1.0, 0.2, 0.06, n=12, rot=(0, 90, 0))
    elif k == "treadmill":
        m.slab(0, 0, 0, 0.8, 1.8, 0.2)
        for sx in (-1, 1):
            m.box(sx * 0.38, -0.8, 0.7, 0.05, 0.05, 1.1, rot=(-10, 0, 0))
        m.box(0, -0.85, 1.3, 0.75, 0.2, 0.25, rot=(25, 0, 0))
    elif k == "bike":
        m.slab(0, 0, 0, 0.5, 1.1, 0.05)
        m.cyl(0, -0.4, 0.35, 0.25, 0.1, n=12, rot=(0, 90, 0))
        m.box(0, 0.05, 0.55, 0.08, 0.08, 0.9, rot=(25, 0, 0))
        m.box(0, 0.2, 0.95, 0.25, 0.3, 0.08)
        m.box(0, -0.4, 1.0, 0.08, 0.08, 0.6)
        m.box(0, -0.45, 1.25, 0.5, 0.06, 0.05)
    elif k == "mat":
        m.slab(0, 0, 0, p.get("w", 0.6), p.get("l", 1.8), p.get("t", 0.01))
    elif k == "dumbbells":
        m.slab(0, 0, 0, 1.6, 0.5, 0.6, rot=(0, 0, 0))
        for j in range(6):
            m.cyl(-0.65 + j * 0.26, -0.1, 0.65, 0.05, 0.3, n=8, rot=(90, 0, 0))
    elif k == "skate_ramp":
        w, h = p["w"], p["h"]
        for j in range(8):
            a = math.pi / 2 * (j + 0.5) / 8
            m.box(0, h * math.sin(a) - h + 0.0, h - h * math.cos(a), w, 0.3, 0.06, rot=(math.degrees(a), 0, 0))
        m.slab(0, 0.15, 0, w, 0.3, h)
    elif k == "ball":
        m.sph(0, 0, p["r"], p["r"], n=10, rings=6)
    elif k == "trampoline":
        m.cyl(0, 0, 0.6, p["r"], 0.06, n=18)
        for j in range(6):
            a = 2 * math.pi * j / 6
            m.post(p["r"] * 0.95 * math.cos(a), p["r"] * 0.95 * math.sin(a), 0, 0.03, 0.6)
    elif k == "climbing":
        m.slab(0, 0.3, 0, p["w"], 0.3, p["h"])
        for j in range(30):
            m.sph(-p["w"] / 2 + 0.2 + ((j * 37) % 100) / 100 * (p["w"] - 0.4), 0.13, 0.3 + ((j * 53) % 100) / 100 * (p["h"] - 0.5), 0.05, n=5, rings=3)


def b_music(m, p):
    k = p["kind"]
    if k == "upright_piano":
        m.slab(0, 0.15, 0, 1.5, 0.3, 1.25)
        m.slab(0, -0.1, 0.65, 1.5, 0.3, 0.12)
        for sx in (-1, 1):
            m.slab(sx * 0.7, -0.15, 0, 0.06, 0.08, 0.65)
    elif k == "grand_piano":
        m.slab(0, 0, 0.65, 1.5, 1.8, 0.35)
        m.slab(0, 0.5, 0.65, 1.0, 1.0, 0.35)
        m.slab(0, -0.95, 0.68, 1.4, 0.25, 0.1)
        for x, y in ((-0.6, -0.7), (0.6, -0.7), (0, 0.9)):
            m.slab(x, y, 0, 0.1, 0.1, 0.65)
        m.box(0, 0.2, 1.4, 1.4, 0.04, 1.4, rot=(50, 0, 0))
    elif k == "drums":
        m.cyl(0, 0.2, 0.3, 0.28, 0.45, n=14, rot=(90, 0, 0))
        for x, y, z, r in ((-0.45, -0.1, 0.6, 0.18), (0.4, -0.1, 0.55, 0.2), (-0.2, 0.05, 0.75, 0.13), (0.2, 0.05, 0.75, 0.13)):
            m.cyl(x, y, z, r, 0.2, n=12)
            m.post(x, y, 0, 0.012, z - 0.1)
        for x in (-0.7, 0.7):
            m.post(x, 0.1, 0, 0.012, 1.0)
            m.cyl(x, 0.1, 1.0, 0.22, 0.01, n=14)
        m.cyl(0, -0.5, 0.25, 0.18, 0.08, n=12)
        m.post(0, -0.5, 0, 0.02, 0.22)
    elif k == "mic":
        m.cyl(0, 0, 0.02, 0.14, 0.04, n=12)
        m.post(0, 0, 0.04, 0.012, p.get("h", 1.5) - 0.1)
        m.cyl(0, 0, p.get("h", 1.5), 0.025, 0.12, n=8, rot=(30, 0, 0))
    elif k == "amp":
        m.slab(0, 0, 0, p["w"], 0.3, p["h"])
    elif k == "speaker":
        m.slab(0, 0, p.get("z", 0), p["w"], p["w"] * 0.9, p["h"])
        m.cyl(0, -p["w"] * 0.45, p.get("z", 0) + p["h"] * 0.35, p["w"] * 0.35, 0.03, n=14, rot=(90, 0, 0))
        if p.get("z"):
            m.post(0, 0, 0, 0.03, p["z"])
            for j in range(3):
                m.box(0.4 * math.cos(j * 2.1), 0.4 * math.sin(j * 2.1), 0.3, 0.05, 0.05, 0.85,
                      rot=(math.degrees(math.sin(j * 2.1)) * -0.6, math.degrees(math.cos(j * 2.1)) * 0.6, 0))
    elif k == "dj":
        m.slab(0, 0, 0, 1.8, 0.7, 0.95)
        m.slab(0, 0, 0.95, 1.6, 0.55, 0.08)
        for sx in (-0.5, 0.5):
            m.cyl(sx, 0, 1.04, 0.16, 0.02, n=14)
    elif k == "truss":
        w, h = p["w"], p["h"]
        for sx in (-1, 1):
            m.slab(sx * w / 2, 0, 0, 0.3, 0.3, h)
        m.slab(0, 0, h - 0.3, w + 0.3, 0.3, 0.3)
        for j in range(int(w / 1.2)):
            m.cyl(-w / 2 + 0.6 + j * 1.2, -0.25, h - 0.45, 0.1, 0.25, n=8)
    elif k == "spotlight":
        for j in range(3):
            a = 2 * math.pi * j / 3
            m.box(0.25 * math.cos(a), 0.25 * math.sin(a), p["h"] / 2, 0.03, 0.03, p["h"] * 1.05,
                  rot=(-math.degrees(math.sin(a)) * 0.25, math.degrees(math.cos(a)) * 0.25, 0))
        m.cyl(0, -0.1, p["h"], 0.15, 0.4, n=12, rot=(70, 0, 0))
    elif k == "guitar":
        m.sph(0, 0, 0.25, 0.18, sz=0.35, n=10) if p.get("lying") else m.cyl(0, 0, 0.3, 0.18, 0.08, n=12, rot=(90, 0, 0))
        m.box(0, 0, 0.75, 0.05, 0.03, 0.6)
        m.slab(0, 0.15, 0, 0.3, 0.3, 0.02)
    elif k == "harp":
        m.box(0, 0, 0.85, 0.08, 0.08, 1.7, rot=(0, -10, 0))
        m.box(0.4, 0, 0.7, 0.1, 0.25, 1.3, rot=(0, 20, 0))
        m.box(0.2, 0, 1.6, 0.6, 0.06, 0.08)
    elif k == "cello":
        m.cyl(0, 0, 0.5, 0.22, 0.18, n=12, rot=(90, 0, 0))
        m.box(0, 0, 1.0, 0.05, 0.04, 0.6)
        m.post(0, 0, 0, 0.01, 0.2)


def b_hospital(m, p):
    k = p["kind"]
    if k == "iv":
        for j in range(5):
            a = 2 * math.pi * j / 5
            m.box(0.15 * math.cos(a), 0.15 * math.sin(a), 0.05, 0.3, 0.03, 0.03, rot=(0, 0, math.degrees(a)))
        m.post(0, 0, 0.05, 0.015, 1.9)
        m.box(0, 0, 1.95, 0.4, 0.02, 0.02)
        m.slab(0.15, 0, 1.6, 0.1, 0.04, 0.25)
    elif k == "monitor":
        m.slab(0, 0, 0, 0.5, 0.5, 0.06)
        m.post(0, 0, 0.06, 0.03, 1.0)
        m.slab(0, -0.05, 1.06, 0.4, 0.15, 0.32)
    elif k == "gurney":
        m.slab(0, 0, 0.8, 0.65, 1.9, 0.1)
        m.legs4(0.6, 1.8, 0.8, t=0.04, round_=True)
        m.slab(0, 0, 0.2, 0.55, 1.7, 0.03)
    elif k == "curtain":
        w = p.get("w", 2.4)
        m.slab(0, 0, 0.15, w, 0.06, 1.9)
        m.slab(0, 0, 2.3, w + 0.1, 0.04, 0.04)
    elif k == "wheelchair":
        for sx in (-1, 1):
            m.wheel(sx * 0.3, 0.1, 0.3, 0.3, 0.04, axis="x", n=14)
            m.wheel(sx * 0.25, -0.35, 0.08, 0.08, 0.04, axis="x", n=8)
        m.slab(0, -0.05, 0.45, 0.45, 0.45, 0.05)
        m.slab(0, 0.2, 0.5, 0.45, 0.04, 0.45)
        for sx in (-1, 1):
            m.slab(sx * 0.25, -0.05, 0.65, 0.05, 0.4, 0.04)
    elif k == "cabinet":
        m.slab(0, 0, 0, 0.6, 0.45, 0.9)
        for k2 in range(4):
            m.slab(0, -0.23, 0.05 + k2 * 0.21, 0.56, 0.01, 0.19)
        m.legs4(0.6, 0.45, 0.05)


def b_school(m, p):
    k = p["kind"]
    if k == "school_desk":
        m.slab(0, 0, 0.7, 0.65, 0.5, 0.03)
        m.legs4(0.6, 0.45, 0.7, t=0.03)
        m.slab(0, 0.05, 0.55, 0.6, 0.4, 0.02)
    elif k == "lectern":
        m.slab(0, 0, 0, 0.55, 0.45, 0.05)
        m.slab(0, 0.05, 0.05, 0.45, 0.35, 1.0)
        m.box(0, -0.02, 1.12, 0.6, 0.45, 0.03, rot=(-18, 0, 0))
    elif k == "globe":
        m.cyl(0, 0, 0.02, 0.12, 0.04, n=10)
        m.post(0, 0, 0.04, 0.01, 0.15)
        m.sph(0, 0, 0.4, 0.22, n=12, rings=7)
    elif k == "easel":
        for sx in (-1, 1):
            m.box(sx * 0.25, 0, 0.8, 0.04, 0.04, 1.7, rot=(0, sx * -8, 0))
        m.box(0, 0.3, 0.75, 0.04, 0.04, 1.5, rot=(-20, 0, 0))
        m.slab(0, -0.04, 0.8, 0.6, 0.04, 0.04)
        m.slab(0, -0.02, 0.84, 0.55, 0.02, 0.7)
    elif k == "flag":
        m.post(0, 0, 0, p.get("r", 0.05), p["h"])
        m.slab(p["fw"] / 2, 0, p["h"] - p["fw"] * 0.65, p["fw"], 0.01, p["fw"] * 0.6)


def b_misc(m, p):
    k = p["kind"]
    if k == "suitcase":
        w, h = p["w"], p["h"]
        m.slab(0, 0, 0.04, w, w * 0.55, h)
        m.slab(0, 0.0, h + 0.04, 0.2, 0.03, 0.06)
        if p.get("handle"):
            m.slab(0, w * 0.25, h + 0.04, 0.2, 0.03, 0.4)
        for sx in (-1, 1):
            m.sph(sx * (w / 2 - 0.04), w * 0.2, 0.03, 0.03)
    elif k == "backpack":
        m.box(0, 0, 0.22, 0.32, 0.18, 0.44)
        m.box(0, -0.1, 0.15, 0.25, 0.06, 0.18)
    elif k == "pallet":
        m.slab(0, 0, 0.1, 1.2, 0.8, 0.03)
        for sy in (-1, 0, 1):
            m.slab(0, sy * 0.35, 0, 1.2, 0.1, 0.1)
        if p.get("load"):
            m.slab(0, 0, 0.13, 1.1, 0.75, p["load"])
    elif k == "sandbags":
        for row in range(p.get("rows", 3)):
            for j in range(4 - row % 2):
                m.box(-0.75 + j * 0.5 + (0.25 if row % 2 else 0), 0, 0.08 + row * 0.15, 0.48, 0.3, 0.16)
    elif k == "umbrella":
        m.cyl(0, 0, 0.05, 0.25, 0.1, n=10)
        m.post(0, 0, 0.1, 0.02, p["h"])
        m.cyl(0, 0, p["h"] - 0.15, p["r"], 0.4, r2=0.03, n=p.get("n", 8))
    elif k == "lounger":
        m.slab(0, 0.2, 0.3, 0.65, 1.3, 0.06)
        m.box(0, -0.6, 0.55, 0.65, 0.65, 0.06, rot=(-50, 0, 0))
        m.legs4(0.6, 1.8, 0.3, t=0.04)
    elif k == "hammock":
        for sy in (-1, 1):
            m.box(0, sy * 1.6, 0.6, 0.06, 0.06, 1.3, rot=(sy * 25, 0, 0))
        m.slab(0, 0, 0, 0.3, 3.6, 0.05)
        m.box(0, 0, 0.6, 0.9, 2.2, 0.05)
    elif k == "swing":
        for sy in (-1, 1):
            for sx in (-1, 1):
                m.box(sx * 1.2, sy * 0.4, 1.1, 0.08, 0.08, 2.3, rot=(sy * 15, 0, 0))
        m.box(0, 0, 2.2, 2.6, 0.08, 0.08)
        for sx in (-0.5, 0.5):
            m.slab(sx, 0, 0.45, 0.45, 0.2, 0.04)
            for sy in (-0.08, 0.08):
                m.post(sx, sy, 0.48, 0.006, 1.7)
    elif k == "slide":
        m.slab(0, 1.1, 0, 0.6, 0.6, 1.5)
        m.box(0, -0.2, 0.75, 0.5, 2.4, 0.05, rot=(-38, 0, 0))
        m.box(0, 1.6, 0.75, 0.45, 0.05, 1.7, rot=(-15, 0, 0))
    elif k == "seesaw":
        m.cyl(0, 0, 0.25, 0.1, 0.5, n=8, rot=(0, 90, 0))
        m.box(0, 0, 0.45, 0.25, 3.0, 0.06, rot=(8, 0, 0))
    elif k == "fountain":
        r = p.get("r", 1.5)
        m.cyl(0, 0, 0.25, r, 0.5, n=20)
        m.post(0, 0, 0.5, 0.15, 0.8)
        m.cyl(0, 0, 1.35, r * 0.4, 0.12, r2=r * 0.45, n=16)
        m.post(0, 0, 1.4, 0.06, 0.5)
    elif k == "statue":
        m.slab(0, 0, 0, p.get("w", 0.8), p.get("w", 0.8), p.get("plinth", 1.0))
        z = p.get("plinth", 1.0)
        m.cyl(0, 0, z + 0.45, 0.16, 0.9, r2=0.12, n=8)
        m.sph(0, 0, z + 1.05, 0.13)
        m.box(0.22, 0, z + 0.85, 0.08, 0.08, 0.5, rot=(0, -30, 0))
    elif k == "campfire":
        for j in range(8):
            a = 2 * math.pi * j / 8
            m.sph(0.45 * math.cos(a), 0.45 * math.sin(a), 0.08, 0.11, n=6, rings=4)
        for j in range(4):
            m.cyl(0, 0, 0.2, 0.05, 0.6, n=6, rot=(35, 0, j * 45))
    elif k == "hay":
        if p.get("round"):
            m.cyl(0, 0, 0.75, 0.75, 1.2, n=14, rot=(0, 90, 0))
        else:
            m.slab(0, 0, 0, 1.0, 0.5, 0.4)
    elif k == "log":
        m.cyl(0, 0, p["r"], p["r"], p["l"], n=9, rot=(0, 90, 0))
    elif k == "stump":
        m.cyl(0, 0, p["h"] / 2, p["r"], p["h"], r2=p["r"] * 0.9, n=9)
    elif k == "cactus":
        h = p["h"]
        m.cyl(0, 0, h / 2, 0.15, h, r2=0.12, n=8)
        m.cyl(0.2, 0, h * 0.5, 0.08, h * 0.35, n=7)
        m.cyl(-0.18, 0, h * 0.65, 0.07, h * 0.3, n=7)
    elif k == "trash":
        b_cylinder_obj(m, dict(r=p.get("r", 0.25), h=p.get("h", 0.8), lid=True, n=12))
    elif k == "dumpster":
        m.slab(0, 0, 0.15, 1.8, 1.0, 1.0)
        m.box(0, 0, 1.2, 1.85, 1.05, 0.06, rot=(8, 0, 0))
        for sx in (-1, 1):
            for sy in (-1, 1):
                m.wheel(sx * 0.75, sy * 0.4, 0.08, 0.08, 0.05, axis="x", n=8)
    elif k == "hydrant":
        m.cyl(0, 0, 0.3, 0.12, 0.6, n=10)
        m.sph(0, 0, 0.62, 0.12, n=8)
        m.cyl(0, 0, 0.4, 0.05, 0.38, n=8, rot=(0, 90, 0))
    elif k == "mailbox":
        m.post(0, 0, 0, 0.04, 1.0)
        m.slab(0, 0, 1.0, 0.25, 0.5, 0.25)
    elif k == "postbox":
        m.cyl(0, 0, 0.75, 0.25, 1.5, n=14)
        m.sph(0, 0, 1.5, 0.27, sz=0.4, n=12)
    elif k == "bollard":
        m.cyl(0, 0, p.get("h", 0.9) / 2, p.get("r", 0.1), p.get("h", 0.9), n=10)
    elif k == "cone":
        m.slab(0, 0, 0, 0.36, 0.36, 0.03)
        m.cyl(0, 0, 0.36, 0.15, 0.66, r2=0.03, n=10)
    elif k == "sign":
        m.post(0, 0, 0, 0.03, p["h"])
        if p.get("round"):
            m.cyl(0, -0.03, p["h"], 0.3, 0.02, n=8 if p.get("octagon") else 16, rot=(90, 0, 0))
        else:
            m.slab(0, -0.03, p["h"] - 0.3, p.get("w", 0.6), 0.02, p.get("sh", 0.45))
    elif k == "traffic_light":
        m.post(0, 0, 0, 0.07, p["h"])
        if p.get("arm"):
            m.box(-1.8, 0, p["h"] - 0.1, 3.6, 0.1, 0.1)
            m.slab(-3.4, -0.1, p["h"] - 1.0, 0.35, 0.3, 0.95)
        m.slab(0, -0.15, p["h"] - 1.4 if p.get("arm") else p["h"] - 1.0, 0.35, 0.3, 0.95)
    elif k == "parking_meter":
        m.post(0, 0, 0, 0.04, 1.1)
        m.slab(0, 0, 1.1, 0.2, 0.15, 0.35)
    elif k == "bike_rack":
        for j in range(p.get("n", 5)):
            x = (j - (p.get("n", 5) - 1) / 2) * 0.6
            for sy in (-1, 1):
                m.post(x, sy * 0.3, 0, 0.025, 0.7)
            m.box(x, 0, 0.72, 0.05, 0.65, 0.05)
    elif k == "newsstand":
        m.slab(0, 0, 0, 0.5, 0.4, 1.1)
        m.box(0, -0.1, 1.15, 0.5, 0.3, 0.1, rot=(25, 0, 0))
    elif k == "billboard":
        w = p["w"]
        for sx in (-1, 1):
            m.post(sx * w / 4, 0.2, 0, 0.15, p["z"])
        m.slab(0, 0, p["z"], w, 0.25, w * 0.4)
    elif k == "shopping_cart":
        m.slab(0, 0, 0.45, 0.55, 0.85, 0.45)
        m.legs4(0.5, 0.8, 0.45, t=0.03)
        m.box(0, 0.48, 0.95, 0.55, 0.04, 0.04)
        for sx in (-1, 1):
            for sy in (-1, 1):
                m.wheel(sx * 0.22, sy * 0.35, 0.05, 0.05, 0.03, axis="x", n=8)
    elif k == "stroller":
        for sx in (-1, 1):
            for sy in (-1, 1):
                m.wheel(sx * 0.25, sy * 0.3, 0.12, 0.12, 0.04, axis="x", n=10)
        m.box(0, 0, 0.55, 0.45, 0.7, 0.35)
        m.box(0, 0.2, 0.8, 0.45, 0.4, 0.06, rot=(-30, 0, 0))
        m.box(0, 0.45, 0.85, 0.04, 0.04, 0.9, rot=(-25, 0, 0))
    elif k == "crate_open":
        m.slab(0, 0, 0, p["w"], p["w"] * 0.7, 0.05)
        for sx in (-1, 1):
            m.slab(sx * p["w"] / 2, 0, 0, 0.03, p["w"] * 0.7, p["h"])
        for sy in (-1, 1):
            m.slab(0, sy * p["w"] * 0.35, 0, p["w"], 0.03, p["h"])
    elif k == "coffin":
        m.slab(0, 0, 0, 0.6, 2.0, 0.5)
    elif k == "cannon":
        m.cyl(0, 0, 0.5, 0.16, 1.6, r2=0.12, n=12, rot=(80, 0, 0))
        for sx in (-1, 1):
            m.wheel(sx * 0.35, 0.2, 0.4, 0.4, 0.08, axis="x", n=12)
    elif k == "anvil":
        m.slab(0, 0, 0, 0.3, 0.3, 0.4)
        m.slab(0, 0, 0.4, 0.2, 0.6, 0.12)
    elif k == "well":
        m.cyl(0, 0, 0.4, 0.8, 0.8, n=14)
        for sx in (-1, 1):
            m.slab(sx * 0.7, 0, 0.8, 0.1, 0.1, 1.2)
        m.box(0, 0, 2.2, 2.0, 1.4, 0.06, rot=(0, 0, 0))
    elif k == "phone_box":
        b_building(m, dict(kind="booth", w=0.9, d=0.9, h=2.4))
    elif k == "food_cart":
        m.slab(0, 0, 0.3, 1.6, 0.8, 0.7)
        for sx in (-1, 1):
            m.wheel(sx * 0.6, 0.3, 0.3, 0.3, 0.06, axis="x", n=12)
        for sx in (-1, 1):
            m.post(sx * 0.75, 0, 1.0, 0.025, 1.1)
        m.slab(0, 0, 2.1, 1.9, 1.1, 0.05)
    elif k == "market_stall":
        w = p.get("w", 2.4)
        m.slab(0, 0, 0, w, 0.9, 0.85)
        for sx in (-1, 1):
            for sy in (-1, 1):
                m.post(sx * (w / 2 - 0.05), sy * 0.45, 0.85, 0.03, 1.4)
        m.box(0, 0, 2.35, w + 0.3, 1.3, 0.05, rot=(-10, 0, 0))
        for j in range(int(w / 0.4)):
            m.sph(-w / 2 + 0.2 + j * 0.4, -0.15, 0.95, 0.12, sz=0.6, n=7)


# ---------------------------------------------------------------- the prop table
# name: (category, tags, builder, base params, {variant: params})

def _v(**kw):
    return kw


ARCH = {}


def arch(name, cat, tags, builder, base, variants):
    ARCH[name] = (cat, tags, builder, base, variants)


# furniture: seating
arch("dining_chair", "furniture", "chair seat dining kitchen wooden", b_chair, _v(w=0.44, d=0.46, seat=0.46, back=0.45),
     {"wood": {}, "slim": _v(w=0.4, back=0.5), "wide": _v(w=0.52), "highback": _v(back=0.75), "round_legs": _v(round=True),
      "armchair": _v(arms=True, w=0.56), "kids": _v(w=0.32, d=0.32, seat=0.32, back=0.3)})
arch("folding_chair", "furniture", "chair folding event metal", b_chair, _v(w=0.44, d=0.44, seat=0.45, back=0.35, round=True, tilt=12),
     {"std": {}, "padded": _v(back=0.4)})
arch("stool", "furniture", "stool seat bar counter kitchen", b_stool, _v(h=0.75, r=0.18),
     {"bar": {}, "bar_back": _v(back=0.3), "counter": _v(h=0.65), "low": _v(h=0.45, r=0.17), "drafting": _v(h=0.85, legs=1),
      "piano": _v(h=0.5, r=0.2, legs=1), "three_leg": _v(legs=3, h=0.6), "milking": _v(legs=3, h=0.3, r=0.15)})
arch("office_chair", "furniture", "chair office swivel desk work", b_office_chair, _v(w=0.5, seat=0.48, back=0.5),
     {"task": {}, "executive": _v(w=0.56, back=0.75, arms=True), "mesh": _v(back=0.55, arms=True), "gaming": _v(w=0.55, back=0.85, arms=True),
      "low": _v(back=0.3)})
arch("sofa", "furniture", "sofa couch settee living room lounge", b_sofa, _v(w=2.1, d=0.92, seats=3, back=0.45),
     {"3seat": {}, "2seat": _v(w=1.6, seats=2), "4seat": _v(w=2.6, seats=4), "loveseat": _v(w=1.35, seats=2),
      "deep": _v(d=1.05, back=0.4), "low": _v(back=0.3, armh=0.5), "chaise": _v(chaise=True), "corner": _v(w=2.4, chaise=True, seats=3),
      "chesterfield": _v(back=0.35, armh=0.72), "modern": _v(back=0.35, armh=0.55)})
arch("armchair", "furniture", "armchair chair lounge club reading", b_armchair, _v(w=0.9, d=0.9, back=0.45),
     {"club": {}, "wingback": _v(back=0.7, armh=0.7), "slipper": _v(w=0.7, armh=0.45), "recliner": _v(w=0.95, d=1.0, back=0.55),
      "lounge": _v(w=1.0, back=0.35)})
arch("bench", "furniture", "bench seat park street", b_bench, _v(w=1.6, d=0.45, h=0.45),
     {"plain": {}, "park": _v(slats=True, back=True), "slatted": _v(slats=True), "long": _v(w=2.4), "short": _v(w=1.0),
      "gym": _v(w=1.2, d=0.3), "church_pew": _v(w=3.0, back=True), "locker_room": _v(w=2.0, d=0.35)})
arch("ottoman", "furniture", "ottoman pouf footstool", b_box, _v(w=0.6, d=0.6, h=0.42),
     {"square": {}, "long": _v(w=1.2, d=0.5), "small": _v(w=0.45, d=0.45, h=0.38)})
arch("bean_bag", "furniture", "bean bag beanbag lounge", b_cylinder_obj, _v(r=0.45, h=0.5, r2=0.3, n=10), {"std": {}, "big": _v(r=0.6, h=0.6)})
# tables
arch("table", "furniture", "table dining kitchen", b_table, _v(w=1.6, d=0.9, h=0.75),
     {"dining": {}, "dining_large": _v(w=2.2, d=1.0), "dining_small": _v(w=1.2, d=0.8), "kitchen": _v(w=1.0, d=0.7),
      "round": _v(w=1.1, round=True), "round_large": _v(w=1.5, round=True), "round_small": _v(w=0.7, round=True),
      "cafe": _v(w=0.6, round=True), "cafe_square": _v(w=0.7, d=0.7), "bistro_high": _v(w=0.6, h=1.05, round=True),
      "folding": _v(w=1.8, d=0.75, leg=0.035, round_legs=True), "farmhouse": _v(w=2.4, d=1.0, leg=0.1),
      "conference": _v(w=3.6, d=1.3), "conference_large": _v(w=5.0, d=1.5), "work": _v(w=1.8, d=0.8, h=0.9, shelf=True),
      "picnic_top": _v(w=1.8, d=0.8, h=0.76, leg=0.08), "craft": _v(w=1.5, d=0.9, h=0.9), "tripod_round": _v(w=0.8, round=True, pedestal=False)})
arch("coffee_table", "furniture", "coffee table low living room", b_table, _v(w=1.1, d=0.6, h=0.42),
     {"rect": {}, "square": _v(w=0.8, d=0.8), "round": _v(w=0.9, round=True), "long": _v(w=1.4, d=0.55, shelf=True),
      "small": _v(w=0.6, d=0.45)})
arch("side_table", "furniture", "side table end table small", b_table, _v(w=0.5, d=0.5, h=0.55),
     {"square": {}, "round": _v(w=0.5, round=True), "tall": _v(h=0.7, shelf=True), "console": _v(w=1.2, d=0.35, h=0.8)})
arch("desk", "furniture", "desk office work study computer", b_desk, _v(w=1.4, d=0.7, h=0.75),
     {"office": {}, "small": _v(w=1.0, d=0.55), "large": _v(w=1.8, d=0.8), "l_shape": _v(w=1.6, l_shape=True),
      "executive": _v(w=2.0, d=0.9), "standing": _v(h=1.1), "reception": _v(w=2.4, d=0.8, h=1.05)})
arch("counter", "kitchen", "counter kitchen cabinet worktop base", b_counter, _v(w=1.2, d=0.62, h=0.9),
     {"base": {}, "long": _v(w=2.4), "short": _v(w=0.6), "sink": _v(sink=True), "hob": _v(hob=True), "island": _v(w=2.0, d=1.0, overhang=True),
      "island_large": _v(w=2.8, d=1.1, overhang=True, sink=True), "bar": _v(w=2.4, d=0.6, h=1.1, overhang=True),
      "shop": _v(w=2.0, d=0.7, h=1.0, doors=False), "checkout": _v(w=1.8, d=0.8, h=0.9, doors=False),
      "reception": _v(w=3.0, d=0.8, h=1.1, doors=False), "bar_long": _v(w=4.5, d=0.65, h=1.1, overhang=True)})
arch("wall_cabinet", "kitchen", "wall cabinet kitchen upper cupboard", b_wall_cabinet, _v(w=1.2, d=0.35, h=0.7),
     {"std": {}, "long": _v(w=2.4), "short": _v(w=0.6), "tall": _v(h=0.9)})
# storage
arch("bookshelf", "storage", "bookshelf bookcase shelves books library", b_shelf, _v(w=0.9, d=0.32, h=1.9, shelves=5, books=True),
     {"tall": {}, "wide": _v(w=1.6), "low": _v(h=0.9, shelves=2), "empty": _v(books=False), "short": _v(h=1.2, shelves=3),
      "library": _v(w=1.2, h=2.3, shelves=6), "cube": _v(w=0.8, h=0.8, shelves=2, books=False), "narrow": _v(w=0.5)})
arch("shelving", "storage", "shelving rack metal warehouse shelf shop", b_rack, _v(w=1.2, d=0.5, h=2.0, shelves=4),
     {"metal": {}, "stocked": _v(goods=True), "warehouse": _v(w=2.5, d=1.0, h=3.0, shelves=3, goods=True), "low": _v(h=1.0, shelves=2, goods=True),
      "shop_aisle": _v(w=2.0, d=0.9, h=1.6, shelves=4, goods=True, back=True), "pantry": _v(w=0.9, d=0.35, h=1.8, shelves=5, goods=True)})
arch("wardrobe", "storage", "wardrobe closet armoire clothes", b_wardrobe, _v(w=1.0, d=0.6, h=2.0),
     {"double": {}, "single": _v(w=0.6, doors=1), "triple": _v(w=1.5, doors=3), "tall": _v(h=2.3, w=1.2)})
arch("dresser", "storage", "dresser chest of drawers drawers bedroom", b_drawers, _v(w=1.0, d=0.48, h=0.85),
     {"std": {}, "tall": _v(w=0.8, h=1.2, rows=5), "wide": _v(w=1.5, rows=3), "nightstand": _v(w=0.45, d=0.4, h=0.55, rows=2),
      "nightstand_lamp": _v(w=0.45, d=0.4, h=0.55, rows=2, lamp=True), "tv_stand": _v(w=1.6, d=0.42, h=0.5, rows=1),
      "filing_cabinet": _v(w=0.47, d=0.62, h=1.3, rows=4), "filing_low": _v(w=0.47, d=0.62, h=0.72, rows=2),
      "sideboard": _v(w=1.8, d=0.45, h=0.8, rows=2)})
arch("locker", "storage", "locker lockers gym school changing room", b_wardrobe, _v(w=0.9, d=0.5, h=1.85, doors=3),
     {"bank3": {}, "bank5": _v(w=1.5, doors=5), "single": _v(w=0.3, doors=1)})
arch("box", "storage", "box cardboard carton package moving", b_box, _v(w=0.5, d=0.4, h=0.35),
     {"medium": {}, "small": _v(w=0.3, d=0.25, h=0.2), "large": _v(w=0.7, d=0.55, h=0.5), "flat": _v(w=0.8, d=0.6, h=0.12),
      "tall": _v(w=0.45, d=0.45, h=0.8)})
arch("crate", "storage", "crate wooden box shipping", b_box, _v(w=0.8, d=0.8, h=0.8, slats=True),
     {"large": {}, "small": _v(w=0.5, d=0.4, h=0.35), "long": _v(w=1.6, d=0.6, h=0.6), "lidded": _v(lid=True)})
arch("chest", "storage", "chest trunk treasure storage", b_box, _v(w=0.9, d=0.5, h=0.5, lid=True), {"std": {}, "small": _v(w=0.6, d=0.35, h=0.35)})
arch("box_pile", "storage", "pile stack boxes moving cardboard clutter", b_stack, _v(w=0.5, d=0.4, h=0.35, nx=3, nz=2),
     {"small": {}, "big": _v(nx=4, nz=3), "tower": _v(nx=1, nz=4), "wide": _v(nx=5, nz=1)})
arch("crate_stack", "storage", "crates stack warehouse dock", b_stack, _v(w=0.8, d=0.8, h=0.8, nx=3, nz=2), {"std": {}, "big": _v(nx=4, nz=3)})
arch("barrel", "storage", "barrel drum oil wine keg", b_cylinder_obj, _v(r=0.3, h=0.88, rings=[0.15, 0.85]),
     {"oil_drum": {}, "wine": _v(r=0.35, h=0.95, rings=[0.1, 0.3, 0.7, 0.9]), "keg": _v(r=0.2, h=0.55, rings=[0.2, 0.8]),
      "plastic": _v(r=0.28, h=0.9, lid=True)})
arch("barrel_stack", "storage", "barrels drums stack", b_stack, _v(w=0.6, d=0.6, h=0.88, nx=3, nz=1, round=True), {"row": {}, "pyramid": _v(nz=2)})
arch("safe", "storage", "safe vault strongbox", b_appliance, _v(w=0.6, d=0.6, h=0.8, kind="safe"), {"small": {}, "large": _v(w=0.9, d=0.8, h=1.5)})
# beds
arch("bed", "bedroom", "bed sleep bedroom mattress", b_bed, _v(w=1.4, l=2.0, h=0.5),
     {"double": {}, "single": _v(w=0.9), "queen": _v(w=1.6, l=2.05), "king": _v(w=1.9, l=2.1, head=0.7), "low": _v(h=0.35, head=0.3),
      "four_post": _v(w=1.6, foot=True, head=1.4), "kids": _v(w=0.8, l=1.6, h=0.4), "hospital": _v(w=0.95, l=2.1, h=0.65, rails=True),
      "bunk": _v(w=0.9, bunk=True, head=0.3), "daybed": _v(w=0.9, foot=True, head=0.6), "futon": _v(w=1.4, h=0.25, head=0.1)})
arch("crib", "bedroom", "crib cot baby nursery", b_box, _v(w=0.7, d=1.25, h=0.95, slats=True), {"std": {}})
# kitchen appliances
arch("fridge", "kitchen", "fridge refrigerator freezer kitchen", b_appliance, _v(w=0.7, d=0.7, h=1.85, kind="fridge"),
     {"std": {}, "double": _v(w=0.95), "mini": _v(w=0.5, d=0.5, h=0.85), "tall": _v(h=2.0), "shop_glass": _v(w=1.2, d=0.75, h=2.0, kind="vending")})
arch("stove", "kitchen", "stove oven cooker range", b_appliance, _v(w=0.6, d=0.62, h=0.9, kind="oven"),
     {"std": {}, "wide": _v(w=0.9), "range": _v(w=1.2)})
arch("dishwasher", "kitchen", "dishwasher", b_appliance, _v(w=0.6, d=0.6, h=0.85, kind="dishwasher"), {"std": {}})
arch("microwave", "kitchen", "microwave oven", b_appliance, _v(w=0.5, d=0.38, h=0.3, kind="microwave"), {"std": {}, "large": _v(w=0.6, d=0.45, h=0.35)})
arch("washing_machine", "kitchen", "washing machine washer laundry dryer", b_appliance, _v(w=0.6, d=0.6, h=0.85, kind="washer"),
     {"std": {}, "stacked": _v(h=1.75), "laundromat": _v(w=0.7, d=0.75, h=1.0)})
arch("water_cooler", "office", "water cooler dispenser office", b_appliance, _v(w=0.32, d=0.32, h=1.0, kind="cooler"), {"std": {}})
arch("pot", "kitchen", "pot pan saucepan cooking", b_cylinder_obj, _v(r=0.12, h=0.15, lid=True, n=12),
     {"sauce": {}, "stock": _v(r=0.18, h=0.3), "pan": _v(r=0.14, h=0.05, lid=False)})
# bathroom
arch("toilet", "bathroom", "toilet wc loo bathroom", b_toilet, _v(kind="toilet"), {"std": {}})
arch("urinal", "bathroom", "urinal restroom", b_toilet, _v(kind="urinal"), {"std": {}})
arch("bathroom_sink", "bathroom", "sink basin washbasin bathroom", b_toilet, _v(kind="sink"), {"pedestal": {}})
arch("vanity", "bathroom", "vanity sink mirror bathroom", b_toilet, _v(kind="vanity"), {"std": {}, "double": _v(w=1.8)})
arch("bathtub", "bathroom", "bathtub tub bath", b_toilet, _v(kind="bathtub"), {"std": {}, "clawfoot": _v(feet=True), "large": _v(w=0.85, l=1.9)})
arch("shower", "bathroom", "shower cubicle stall", b_toilet, _v(kind="shower"), {"std": {}, "large": _v(w=1.2)})
# tech
arch("tv", "tech", "tv television screen", b_tv, _v(w=1.2),
     {"55in": {}, "32in": _v(w=0.72), "75in": _v(w=1.68), "wall": _v(w=1.4, stand=False, z=1.2), "wall_large": _v(w=1.9, stand=False, z=1.1)})
arch("monitor", "tech", "monitor computer screen display pc", b_screen, _v(kind="monitor", w=0.55), {"std": {}, "wide": _v(w=0.8), "small": _v(w=0.45)})
arch("laptop", "tech", "laptop notebook computer", b_screen, _v(kind="laptop"), {"open": {}})
arch("whiteboard", "office", "whiteboard board office meeting", b_screen, _v(kind="board", w=1.8, h=1.2, z=0.9),
     {"wall": {}, "mobile": _v(stand=True), "chalkboard": _v(w=3.0, h=1.2), "small": _v(w=1.0, h=0.8, z=1.1), "noticeboard": _v(w=1.2, h=0.9, z=1.1)})
arch("projector_screen", "office", "projector screen presentation", b_screen, _v(kind="projector", w=2.0), {"std": {}, "large": _v(w=3.0)})
arch("server_rack", "tech", "server rack datacenter computer", b_appliance, _v(w=0.6, d=1.0, h=2.0, kind="server"), {"std": {}, "half": _v(h=1.2)})
arch("vending_machine", "street", "vending machine snacks drinks", b_appliance, _v(w=0.95, d=0.8, h=1.85, kind="vending"), {"std": {}, "slim": _v(w=0.7)})
arch("atm", "street", "atm cash machine bank", b_appliance, _v(w=0.6, d=0.6, h=1.6, kind="atm"), {"std": {}})
arch("arcade_machine", "entertainment", "arcade machine game cabinet", b_appliance, _v(w=0.7, d=0.85, h=1.8, kind="arcade"), {"std": {}})
arch("jukebox", "entertainment", "jukebox music", b_appliance, _v(w=0.9, d=0.6, h=1.3, kind="jukebox"), {"std": {}})
arch("printer", "office", "printer copier photocopier", b_appliance, _v(w=0.6, d=0.6, h=1.0, kind="washer"), {"copier": {}, "desk": _v(w=0.45, d=0.4, h=0.3)})
# lamps
arch("lamp", "lighting", "lamp light floor lamp", b_lamp, _v(h=1.6, kind="floor"),
     {"floor": {}, "floor_tall": _v(h=1.85, shade=0.25), "arc": _v(h=2.0, kind="arc"), "desk": _v(kind="desk", h=0.45),
      "table": _v(kind="table", h=0.55), "pendant": _v(kind="pendant", h=2.2), "pendant_low": _v(kind="pendant", h=1.6),
      "chandelier": _v(kind="chandelier", h=2.3), "chandelier_large": _v(kind="chandelier", h=2.4, arms=10)})
arch("street_lamp", "street", "street lamp lamp post light pole", b_lamp, _v(h=4.0, kind="street"),
     {"classic": {}, "double": _v(double=True, h=4.5), "modern": _v(modern=True, h=6.0), "short": _v(h=3.0)})
# decor & plants
arch("plant", "decor", "plant pot potted houseplant greenery", b_cylinder_obj, _v(r=0.16, h=0.35, r2=0.12, plant=0.3),
     {"small": {}, "tiny": _v(r=0.08, h=0.12, r2=0.06, plant=0.12), "medium": _v(r=0.22, h=0.45, plant=0.45),
      "large": _v(r=0.3, h=0.55, plant=0.7), "bush": _v(r=0.3, h=0.45, plant=None, bush=0.5), "tree": _v(r=0.28, h=0.5, plant=None, stem=1.2, crown=0.45),
      "tall_tree": _v(r=0.32, h=0.55, plant=None, stem=1.8, crown=0.55), "planter_box": _v(r=0.45, h=0.5, n=4, bush=0.35, plant=None)})
arch("vase", "decor", "vase urn pottery", b_cylinder_obj, _v(r=0.1, h=0.35, r2=0.06, n=12), {"std": {}, "floor": _v(r=0.2, h=0.8, r2=0.1), "bowl": _v(r=0.15, h=0.1, r2=0.2)})
arch("rug", "decor", "rug carpet mat", b_box, _v(w=2.0, d=1.4, h=0.01),
     {"medium": {}, "large": _v(w=3.0, d=2.0), "small": _v(w=1.2, d=0.8), "runner": _v(w=0.8, d=3.0), "round": _v(w=1.6, d=1.6)})
arch("picture", "decor", "picture painting frame art poster", b_screen, _v(kind="board", w=0.8, h=0.6, z=1.3),
     {"medium": {}, "large": _v(w=1.5, h=1.0, z=1.2), "small": _v(w=0.4, h=0.5, z=1.4), "poster": _v(w=0.6, h=0.9, z=1.2)})
arch("mirror", "decor", "mirror", b_screen, _v(kind="board", w=0.6, h=1.6, z=0.2, stand=True), {"standing": {}, "wall": _v(stand=False, z=1.1, h=0.9)})
arch("curtain", "decor", "curtain drapes", b_hospital, _v(kind="curtain", w=1.6), {"std": {}, "wide": _v(w=3.0)})
arch("clock", "decor", "grandfather clock tall clock", b_box, _v(w=0.5, d=0.35, h=2.0), {"grandfather": {}})
arch("statue", "decor", "statue sculpture monument plinth", b_misc, _v(kind="statue"),
     {"plinth": {}, "tall": _v(plinth=2.0, w=1.2), "small": _v(plinth=0.6, w=0.5)})
arch("fountain", "decor", "fountain water plaza park", b_misc, _v(kind="fountain"), {"medium": {}, "large": _v(r=2.5), "small": _v(r=0.9)})
# street
arch("trash_can", "street", "trash can bin rubbish garbage waste", b_misc, _v(kind="trash"),
     {"std": {}, "small": _v(r=0.17, h=0.6), "wheelie": _v(r=0.3, h=1.05), "office": _v(r=0.15, h=0.4)})
arch("dumpster", "street", "dumpster skip garbage alley", b_misc, _v(kind="dumpster"), {"std": {}})
arch("hydrant", "street", "fire hydrant", b_misc, _v(kind="hydrant"), {"std": {}})
arch("mailbox", "street", "mailbox letterbox post", b_misc, _v(kind="mailbox"), {"post": {}})
arch("postbox", "street", "postbox pillar box mail", b_misc, _v(kind="postbox"), {"std": {}})
arch("bollard", "street", "bollard post", b_misc, _v(kind="bollard"), {"std": {}, "short": _v(h=0.5, r=0.12), "thick": _v(h=0.8, r=0.2)})
arch("traffic_cone", "street", "traffic cone roadworks", b_misc, _v(kind="cone"), {"std": {}})
arch("road_sign", "street", "sign road sign street sign", b_misc, _v(kind="sign", h=2.4),
     {"square": {}, "round": _v(round=True), "stop": _v(round=True, octagon=True), "tall": _v(h=3.0), "wide": _v(w=1.2, sh=0.6)})
arch("traffic_light", "street", "traffic light signal", b_misc, _v(kind="traffic_light", h=3.2), {"post": {}, "arm": _v(h=5.5, arm=True)})
arch("parking_meter", "street", "parking meter", b_misc, _v(kind="parking_meter"), {"std": {}})
arch("bike_rack", "street", "bike rack bicycle stand", b_misc, _v(kind="bike_rack"), {"5": {}, "3": _v(n=3), "8": _v(n=8)})
arch("newsstand", "street", "newspaper box newsstand", b_misc, _v(kind="newsstand"), {"std": {}})
arch("billboard", "street", "billboard advert sign", b_misc, _v(kind="billboard", w=6.0, z=4.0), {"std": {}, "small": _v(w=3.0, z=2.0)})
arch("bus_shelter", "street", "bus stop shelter", b_building, _v(kind="shelter", w=3.0, d=1.4, h=2.4), {"std": {}, "long": _v(w=5.0)})
arch("phone_booth", "street", "phone booth phone box telephone", b_building, _v(kind="booth", w=0.9, d=0.9, h=2.4), {"std": {}})
arch("kiosk", "street", "kiosk stand booth ticket newsagent", b_building, _v(kind="kiosk", w=2.0, d=1.5, h=2.4), {"std": {}, "small": _v(w=1.4, d=1.2)})
arch("food_cart", "street", "food cart hot dog stand vendor", b_misc, _v(kind="food_cart"), {"std": {}})
arch("market_stall", "street", "market stall stand vendor fruit", b_misc, _v(kind="market_stall"), {"std": {}, "wide": _v(w=3.4), "small": _v(w=1.6)})
arch("umbrella", "outdoor", "umbrella parasol patio beach shade", b_misc, _v(kind="umbrella", h=2.3, r=1.2),
     {"patio": {}, "large": _v(r=1.6, h=2.5), "beach": _v(r=1.0, h=2.0, n=10), "square": _v(n=4, r=1.5)})
# vehicles
arch("car", "vehicle", "car vehicle automobile", b_car, _v(l=4.5, w=1.8, h=1.45),
     {"sedan": {}, "hatchback": _v(l=4.0, cab=(-0.25, 0.42)), "coupe": _v(l=4.4, h=1.3, cab=(-0.15, 0.25)),
      "sports": _v(l=4.4, w=1.9, h=1.15, body=0.42, cab=(-0.1, 0.22), wr=0.33), "suv": _v(l=4.7, w=1.9, h=1.75, cab=(-0.3, 0.42), wr=0.38),
      "wagon": _v(l=4.8, cab=(-0.25, 0.45)), "taxi": _v(roof=True), "police": _v(roof=True, l=4.9),
      "compact": _v(l=3.6, w=1.65, h=1.5, cab=(-0.25, 0.42), wr=0.3), "limo": _v(l=6.5, cab=(-0.38, 0.4))})
arch("pickup_truck", "vehicle", "pickup truck ute", b_car, _v(l=5.3, w=1.95, h=1.85, cab=(-0.38, -0.02), bed=True, wr=0.4), {"std": {}, "long": _v(l=5.8)})
arch("van", "vehicle", "van minivan delivery", b_car, _v(l=5.0, w=2.0, h=2.2, cab=(-0.42, 0.45), body=0.9, wr=0.36),
     {"delivery": {}, "minivan": _v(l=4.9, h=1.75, body=0.75), "camper": _v(l=5.5, h=2.6)})
arch("bus", "vehicle", "bus coach", b_car, _v(l=12.0, w=2.55, h=3.1, cab=(-0.48, 0.48), body=1.0, wr=0.5, axle=0.36),
     {"city": {}, "coach": _v(h=3.5), "school": _v(l=10.0), "minibus": _v(l=7.0, h=2.6, wr=0.4)})
arch("truck", "vehicle", "truck lorry semi", b_car, _v(l=8.0, w=2.5, h=3.5, cab=(-0.48, -0.2), body=2.4, wr=0.5),
     {"box": {}, "flatbed": _v(body=0.9, h=3.0), "fire_engine": _v(l=9.0, h=3.2, body=1.6, roof=True), "garbage": _v(l=8.5, body=2.0)})
arch("motorbike", "vehicle", "motorbike motorcycle", b_bike, _v(kind="moto", r=0.32, tank=True), {"std": {}, "cruiser": _v(bodyh=0.3)})
arch("scooter", "vehicle", "scooter vespa moped", b_bike, _v(kind="moto", r=0.25, bodyh=0.4), {"std": {}})
arch("bicycle", "vehicle", "bicycle bike cycle", b_bike, _v(kind="bicycle"), {"std": {}, "kids": _v(r=0.25)})
arch("golf_cart", "vehicle", "golf cart buggy", b_car, _v(l=2.4, w=1.2, h=1.8, cab=(-0.45, 0.45), body=0.4, wr=0.22), {"std": {}})
arch("forklift", "vehicle", "forklift warehouse", b_car, _v(l=2.8, w=1.2, h=2.2, cab=(-0.2, 0.35), body=0.8, wr=0.3), {"std": {}})
arch("boat", "vehicle", "boat rowing boat dinghy", b_cylinder_obj, _v(r=0.7, h=0.5, n=6, r2=0.9), {"rowboat": {}})
arch("shopping_cart", "shop", "shopping cart trolley supermarket", b_misc, _v(kind="shopping_cart"), {"std": {}})
arch("stroller", "misc", "stroller pram pushchair baby", b_misc, _v(kind="stroller"), {"std": {}})
arch("wheelchair", "hospital", "wheelchair", b_hospital, _v(kind="wheelchair"), {"std": {}})
# nature
arch("tree", "nature", "tree", b_tree, _v(h=5.0, crown=1.8),
     {"oak": {}, "small": _v(h=3.0, crown=1.1, trunk=0.08), "large": _v(h=7.0, crown=2.6, trunk=0.2),
      "pine": _v(kind="conifer", h=7.0, crown=1.6), "pine_small": _v(kind="conifer", h=3.5, crown=1.0), "fir": _v(kind="conifer", h=10.0, crown=2.2),
      "palm": _v(kind="palm", h=6.0, crown=1.5, trunk=0.15), "palm_short": _v(kind="palm", h=3.5, crown=1.2),
      "dead": _v(kind="dead", h=4.0, crown=1.2), "birch": _v(kind="birch", h=6.0, crown=1.2), "sapling": _v(h=2.0, crown=0.6, trunk=0.04)})
arch("bush", "nature", "bush shrub hedge", b_bush, _v(s=1.0),
     {"round": {}, "small": _v(s=0.6), "large": _v(s=1.6, n=6), "hedge": _v(s=0.8, hedge=3.0), "hedge_long": _v(s=0.9, hedge=6.0)})
arch("rock", "nature", "rock stone boulder", b_rock, _v(s=0.8),
     {"medium": {}, "small": _v(s=0.4), "boulder": _v(s=1.8), "cluster": _v(s=0.9, cluster=True), "huge": _v(s=3.0)})
arch("log", "nature", "log fallen tree timber", b_misc, _v(kind="log", r=0.22, l=3.0), {"std": {}, "short": _v(l=1.4), "big": _v(r=0.4, l=4.5)})
arch("stump", "nature", "stump tree stump", b_misc, _v(kind="stump", r=0.35, h=0.5), {"std": {}})
arch("cactus", "nature", "cactus desert", b_misc, _v(kind="cactus", h=2.0), {"std": {}, "small": _v(h=0.9)})
arch("hay_bale", "nature", "hay bale straw farm", b_misc, _v(kind="hay"), {"square": {}, "round": _v(round=True)})
arch("campfire", "outdoor", "campfire fire pit", b_misc, _v(kind="campfire"), {"std": {}})
arch("well", "outdoor", "well water village", b_misc, _v(kind="well"), {"std": {}})
# structure
arch("wall", "structure", "wall partition", b_structure, _v(kind="wall", w=4.0, h=2.8),
     {"room": {}, "short": _v(w=2.0), "long": _v(w=8.0), "low": _v(h=1.0), "tall": _v(h=4.0), "garden": _v(h=1.6, t=0.3)})
arch("curb", "street", "curb kerb sidewalk edge road edge", b_structure, _v(kind="wall", w=20.0, h=0.15, t=0.3),
     {"std": {}, "short": _v(w=8.0), "high": _v(h=0.3)})
arch("doorway", "structure", "door doorway wall entrance", b_structure, _v(kind="door_wall", w=4.0, h=2.8),
     {"open": {}, "with_door": _v(door=True), "double": _v(dw=1.6), "wide": _v(w=6.0, dw=2.4)})
arch("window_wall", "structure", "window wall", b_structure, _v(kind="window_wall", w=4.0, h=2.8),
     {"std": {}, "wide": _v(ww=2.4), "tall": _v(ww=1.4, wz=0.3, wh=2.1), "high": _v(wz=1.6, wh=0.7)})
arch("stairs", "structure", "stairs steps staircase", b_structure, _v(kind="stairs", n=8, w=1.2),
     {"short": {}, "long": _v(n=15), "wide": _v(w=3.0, n=6), "railed": _v(n=12, rail=True), "porch": _v(n=3, w=2.0)})
arch("ramp", "structure", "ramp slope incline", b_structure, _v(kind="ramp", w=1.2, l=3.0, h=0.5), {"std": {}, "steep": _v(h=1.2), "wide": _v(w=3.0)})
arch("platform", "structure", "platform stage riser podium", b_structure, _v(kind="platform", w=4.0, d=3.0, h=0.6),
     {"stage": {}, "large_stage": _v(w=8.0, d=5.0, h=1.0, steps=True), "riser": _v(w=2.0, d=1.0, h=0.4), "podium": _v(w=1.2, d=1.2, h=0.3),
      "loading_dock": _v(w=6.0, d=4.0, h=1.2, steps=True)})
arch("column", "structure", "column pillar", b_structure, _v(kind="column", h=3.0, r=0.25),
     {"classic": {}, "tall": _v(h=6.0, r=0.4), "square": _v(square=True), "concrete": _v(square=True, r=0.3, h=4.0)})
arch("arch", "structure", "arch archway gate", b_structure, _v(kind="arch", w=3.0, h=3.0), {"std": {}, "large": _v(w=5.0, h=4.0)})
arch("fence", "structure", "fence", b_structure, _v(kind="fence", w=4.0, h=1.8),
     {"panel": {}, "picket": _v(style="picket", h=1.0), "rail": _v(style="rail", h=1.2), "chainlink": _v(style="chain", h=2.0),
      "long_panel": _v(w=10.0), "long_picket": _v(w=10.0, style="picket", h=1.0), "tall_chainlink": _v(style="chain", h=3.0, w=8.0)})
arch("railing", "structure", "railing balustrade handrail", b_structure, _v(kind="railing", w=3.0), {"std": {}, "long": _v(w=8.0)})
arch("barrier", "street", "barrier barricade roadblock", b_structure, _v(kind="barrier", w=2.0), {"police": {}, "jersey": _v(jersey=True, w=3.0)})
arch("gate", "structure", "gate iron gate", b_structure, _v(kind="gate", w=3.0, h=2.0), {"std": {}, "small": _v(w=1.0, h=1.2)})
arch("shipping_container", "structure", "shipping container cargo container", b_structure, _v(kind="container", l=6.06), {"20ft": {}, "40ft": _v(l=12.2)})
arch("scaffold", "structure", "scaffold scaffolding construction", b_structure, _v(kind="scaffold", w=3.0, d=1.2, h=6.0), {"std": {}, "low": _v(h=4.0)})
arch("ladder", "structure", "ladder", b_structure, _v(kind="ladder", h=3.0), {"std": {}, "short": _v(h=2.0)})
arch("pallet", "storage", "pallet skid", b_misc, _v(kind="pallet"), {"empty": {}, "loaded": _v(load=0.9), "half": _v(load=0.4)})
arch("sandbags", "outdoor", "sandbags barricade", b_misc, _v(kind="sandbags"), {"low": {}, "high": _v(rows=5)})
# buildings
arch("house", "building", "house home cottage", b_building, _v(kind="house", w=8.0, d=7.0, h=3.0),
     {"bungalow": {}, "two_storey": _v(h=6.0, floors=2), "cottage": _v(w=6.0, d=5.0, h=2.6, roof=2.0), "large": _v(w=12.0, d=9.0, h=6.0, floors=2)})
arch("building", "building", "building block facade apartments office", b_building, _v(kind="flat", w=10.0, d=8.0, h=9.0),
     {"3floor": {}, "5floor": _v(h=15.0), "low": _v(h=4.0), "wide": _v(w=20.0), "tower": _v(kind="tower", w=12.0, d=12.0, h=40.0),
      "narrow": _v(w=6.0, h=12.0)})
arch("shop_front", "building", "shop storefront store cafe front", b_building, _v(kind="shopfront", w=6.0, d=4.0, h=4.0), {"std": {}, "wide": _v(w=10.0)})
arch("shed", "building", "shed hut cabin", b_building, _v(kind="shed", w=2.5, d=2.0, h=2.2), {"std": {}, "large": _v(w=4.0, d=3.0, h=2.6)})
arch("garage", "building", "garage", b_building, _v(kind="garage", w=3.5, d=6.0, h=2.8), {"single": {}, "double": _v(w=6.0)})
arch("tent", "outdoor", "tent camping", b_building, _v(kind="tent", w=2.2, d=2.4, h=1.3), {"dome": {}, "large": _v(w=4.0, d=5.0, h=2.5)})
arch("gazebo", "outdoor", "gazebo pavilion bandstand", b_building, _v(kind="gazebo", w=3.5, d=3.5, h=2.4), {"std": {}})
# sport & play
arch("basketball_hoop", "sport", "basketball hoop basket", b_sport, _v(kind="hoop"), {"std": {}})
arch("goal", "sport", "goal football soccer net", b_sport, _v(kind="goal", w=7.32, h=2.44), {"full": {}, "small": _v(w=3.0, h=2.0)})
arch("sport_net", "sport", "tennis net volleyball net badminton", b_sport, _v(kind="net", w=10.0, h=1.0),
     {"tennis": {}, "volleyball": _v(w=9.5, h=2.4), "badminton": _v(w=6.1, h=1.55)})
arch("ping_pong_table", "sport", "ping pong table tennis", b_sport, _v(kind="pingpong"), {"std": {}})
arch("pool_table", "sport", "pool table billiards snooker", b_sport, _v(kind="pool"), {"std": {}})
arch("boxing_ring", "sport", "boxing ring fight", b_sport, _v(kind="ring"), {"std": {}, "small": _v(w=4.5)})
arch("punching_bag", "sport", "punching bag heavy bag boxing", b_sport, _v(kind="bag"), {"std": {}})
arch("weight_bench", "sport", "weight bench bench press gym", b_sport, _v(kind="bench_press"), {"std": {}})
arch("treadmill", "sport", "treadmill running machine gym", b_sport, _v(kind="treadmill"), {"std": {}})
arch("exercise_bike", "sport", "exercise bike spin bike gym", b_sport, _v(kind="bike"), {"std": {}})
arch("yoga_mat", "sport", "yoga mat exercise mat", b_sport, _v(kind="mat"), {"std": {}, "gym_mat": _v(w=1.2, l=2.0, t=0.05)})
arch("dumbbell_rack", "sport", "dumbbell rack weights", b_sport, _v(kind="dumbbells"), {"std": {}})
arch("skate_ramp", "sport", "skate ramp quarter pipe skatepark", b_sport, _v(kind="skate_ramp", w=3.0, h=1.5), {"std": {}, "small": _v(w=2.0, h=0.8)})
arch("ball", "sport", "ball football basketball beach ball", b_sport, _v(kind="ball", r=0.11), {"football": {}, "basketball": _v(r=0.12), "beach": _v(r=0.25), "exercise": _v(r=0.33)})
arch("trampoline", "sport", "trampoline", b_sport, _v(kind="trampoline", r=1.8), {"std": {}, "small": _v(r=1.2)})
arch("climbing_wall", "sport", "climbing wall bouldering", b_sport, _v(kind="climbing", w=4.0, h=4.0), {"std": {}, "wide": _v(w=8.0)})
arch("swing_set", "outdoor", "swing set playground", b_misc, _v(kind="swing"), {"std": {}})
arch("slide", "outdoor", "slide playground", b_misc, _v(kind="slide"), {"std": {}})
arch("seesaw", "outdoor", "seesaw teeter totter playground", b_misc, _v(kind="seesaw"), {"std": {}})
arch("sun_lounger", "outdoor", "sun lounger deck chair pool beach", b_misc, _v(kind="lounger"), {"std": {}})
arch("hammock", "outdoor", "hammock", b_misc, _v(kind="hammock"), {"std": {}})
# music & stage
arch("piano", "music", "piano", b_music, _v(kind="upright_piano"), {"upright": {}, "grand": _v(kind="grand_piano")})
arch("drum_kit", "music", "drum kit drums", b_music, _v(kind="drums"), {"std": {}})
arch("mic_stand", "music", "microphone mic stand", b_music, _v(kind="mic"), {"std": {}, "short": _v(h=1.0)})
arch("amp", "music", "amplifier amp guitar amp", b_music, _v(kind="amp", w=0.6, h=0.5), {"combo": {}, "stack": _v(w=0.75, h=1.5)})
arch("speaker", "music", "speaker loudspeaker pa", b_music, _v(kind="speaker", w=0.5, h=0.8),
     {"floor": {}, "small": _v(w=0.25, h=0.35), "on_stand": _v(w=0.4, h=0.6, z=1.3), "stack": _v(w=0.8, h=1.8)})
arch("dj_booth", "music", "dj booth decks turntables", b_music, _v(kind="dj"), {"std": {}})
arch("stage_truss", "music", "truss stage lighting rig", b_music, _v(kind="truss", w=8.0, h=5.0), {"std": {}, "small": _v(w=4.0, h=3.5)})
arch("spotlight", "music", "spotlight light stand studio light", b_music, _v(kind="spotlight", h=1.8), {"std": {}, "tall": _v(h=2.4)})
arch("guitar_stand", "music", "guitar", b_music, _v(kind="guitar"), {"std": {}})
arch("harp", "music", "harp", b_music, _v(kind="harp"), {"std": {}})
arch("cello", "music", "cello double bass", b_music, _v(kind="cello"), {"std": {}})
# hospital & school
arch("iv_stand", "hospital", "iv stand drip pole hospital", b_hospital, _v(kind="iv"), {"std": {}})
arch("medical_monitor", "hospital", "medical monitor heart monitor hospital", b_hospital, _v(kind="monitor"), {"std": {}})
arch("gurney", "hospital", "gurney stretcher trolley", b_hospital, _v(kind="gurney"), {"std": {}})
arch("medical_cabinet", "hospital", "medical cabinet cart drawers", b_hospital, _v(kind="cabinet"), {"std": {}})
arch("school_desk", "school", "school desk classroom", b_school, _v(kind="school_desk"), {"std": {}})
arch("lectern", "school", "lectern podium pulpit speech", b_school, _v(kind="lectern"), {"std": {}})
arch("globe", "school", "globe", b_school, _v(kind="globe"), {"std": {}})
arch("easel", "school", "easel painting art", b_school, _v(kind="easel"), {"std": {}})
arch("flag_pole", "outdoor", "flag pole flagpole", b_school, _v(kind="flag", h=6.0, fw=1.5), {"std": {}, "small": _v(h=2.2, fw=0.8, r=0.02)})
# misc
arch("suitcase", "misc", "suitcase luggage bag travel", b_misc, _v(kind="suitcase", w=0.45, h=0.65),
     {"carry_on": {}, "large": _v(w=0.5, h=0.75, handle=True), "small": _v(w=0.4, h=0.5)})
arch("backpack", "misc", "backpack rucksack bag", b_misc, _v(kind="backpack"), {"std": {}})
arch("coffin", "misc", "coffin casket", b_misc, _v(kind="coffin"), {"std": {}})
arch("cannon", "misc", "cannon", b_misc, _v(kind="cannon"), {"std": {}})
arch("anvil", "misc", "anvil", b_misc, _v(kind="anvil"), {"std": {}})
arch("open_crate", "storage", "open crate fruit crate", b_misc, _v(kind="crate_open", w=0.5, h=0.3), {"std": {}, "large": _v(w=1.0, h=0.6)})


# ---------------------------------------------------------------- generated sizes (fill to ~1,000)
# Many real props are the same shape at other sizes. These scale families add sized variants of the shapes
# above, each named by its size, so a search for "table 2 m" or "big box" finds one.
SCALES = {"xs": 0.6, "s": 0.8, "l": 1.25, "xl": 1.5}
SCALE_FAMILIES = ["table", "coffee_table", "desk", "counter", "bookshelf", "shelving", "wardrobe", "dresser", "box", "crate",
                  "bed", "sofa", "armchair", "bench", "rug", "plant", "tree", "bush", "rock", "wall", "platform", "fence", "building",
                  "house", "car", "barrel", "lamp", "stairs", "picture", "whiteboard", "speaker", "kiosk", "shed", "tent", "market_stall",
                  "umbrella", "column", "stool", "dining_chair", "tv", "box_pile", "trash_can", "road_sign", "statue"]
_SCALE_KEYS = ("w", "d", "h", "l", "r", "s", "crown", "r2", "seat", "back", "plant", "bush", "stem", "hedge", "trunk")


def _scaled(params, k):
    out = dict(params)
    for key in _SCALE_KEYS:
        if isinstance(out.get(key), (int, float)):
            out[key] = out[key] * k
    return out


def _build_table():
    props = {}
    for an, (cat, tags, fn, base, variants) in ARCH.items():
        for vn, vp in variants.items():
            name = f"{an}_{vn}"
            props[name] = dict(name=name, arch=an, variant=vn, cat=cat, tags=tags + " " + vn.replace("_", " "),
                               fn=fn, p=dict(base, **vp))
    for an in SCALE_FAMILIES:
        for vn in list(ARCH[an][4]):
            for sn, k in SCALES.items():
                if len(props) >= 1100:
                    break
                src = props[f"{an}_{vn}"]
                name = f"{an}_{vn}_{sn}"
                props[name] = dict(src, name=name, variant=f"{vn}_{sn}", p=_scaled(src["p"], k),
                                   tags=src["tags"] + {"xs": " tiny mini", "s": " small", "l": " large big", "xl": " huge extra large"}[sn])
    return props


PROPS = _build_table()
_GEOM = {}


def geometry(name):
    """(verts, faces) of a catalog prop in its local frame (cached)."""
    if name not in _GEOM:
        pr = PROPS[name]
        m = M()
        pr["fn"](m, pr["p"])
        _GEOM[name] = (m.v, m.f)
    return _GEOM[name]


SHELL_KINDS = ("window_wall", "door_wall")


def piece_geometry(piece):
    """(verts, faces) for one set piece: a catalog prop, or a window/door wall shell piece. None for plain boxes."""
    t = piece.get("type")
    if t in SHELL_KINDS:
        m = M()
        b_structure(m, dict(piece, kind=t))
        return m.v, m.f
    if t in PROPS:
        return geometry(t)
    return None


def info(name):
    """Plain facts about one prop: size (m), top height, category, tags."""
    pr = PROPS[name]
    v, f = geometry(name)
    xs, ys, zs = zip(*v)
    return {"name": name, "category": pr["cat"], "size": [round(max(xs) - min(xs), 2), round(max(ys) - min(ys), 2), round(max(zs), 2)],
            "tags": pr["tags"], "faces": len(f)}


def has(name):
    return name in PROPS


# ---------------------------------------------------------------- search

_WORD = re.compile(r"[a-z0-9]+")
SYN = {"couch": "sofa", "settee": "sofa", "cupboard": "cabinet", "closet": "wardrobe", "bin": "trash", "garbage": "trash",
       "rubbish": "trash", "automobile": "car", "lorry": "truck", "lamppost": "street lamp", "pole": "post", "tv": "tv television",
       "computer": "monitor laptop", "seat": "chair", "stool": "stool", "shrub": "bush", "stone": "rock", "boulder": "rock",
       "plant": "plant", "flowers": "plant", "trolley": "cart", "luggage": "suitcase", "fridge": "fridge", "bath": "bathtub",
       "loo": "toilet", "restroom": "toilet", "podium": "lectern platform", "stage": "platform stage", "steps": "stairs",
       "staircase": "stairs", "board": "whiteboard", "bicycle": "bicycle", "bike": "bicycle motorbike", "motorcycle": "motorbike",
       "kitchen": "kitchen", "pram": "stroller", "drum": "barrel drum_kit", "big": "large", "huge": "xl", "tiny": "xs",
       "little": "small", "tall": "tall", "long": "long", "round": "round", "wooden": "wood"}


STOP = set("a an the and or of in on at to for with from by her his she he they it its is are was be this that then into onto "
           "near next by up down out over under some any one two three very just set scene put place add make have has".split())


def _words(text):
    out = []
    for w in _WORD.findall(str(text).lower()):
        if w in STOP or w.isdigit():
            continue
        out.append(w)
        if w.endswith("s") and len(w) > 3:
            out.append(w[:-1])
        if w.endswith("es") and len(w) > 4:
            out.append(w[:-2])
        out += SYN.get(w, "").split()
    return out


def _score(words, name, tags, cat):
    nw = set(name.split("_"))
    tw = set(_words(tags)) | {cat}
    s = 0.0
    for w in words:
        if w in nw:
            s += 3
        elif w in tw:
            s += 2
        elif len(w) > 3 and any(t.startswith(w) or w.startswith(t) for t in tw if len(t) > 3):
            s += 0.8
    return s - len(name) * 0.002   # shorter (more basic) names first on ties


def search_props(q="", category=None, limit=40):
    """Props for a text. Each object word in the text gets its own best matches (so "sofa and a round table"
    lists sofas and round tables), then the lists are interleaved."""
    words = list(dict.fromkeys(_words(q)))
    rows = {}
    for n, pr in PROPS.items():
        if category and pr["cat"] != category:
            continue
        sc = _score(words, n, pr["tags"], pr["cat"]) if words else 0
        if words and sc <= 0:
            continue
        if pr["variant"].rsplit("_", 1)[-1] in SCALES:
            sc -= 0.3          # plain sizes before the scaled copies
        rows[n] = sc
    if not words:
        return [info(n) for n in sorted(rows)[:limit]]
    per_word = []
    for w in words:
        hits = [n for n in rows if w in PROPS[n]["arch"].split("_") or w in PROPS[n]["variant"].split("_")]
        if hits:
            hits.sort(key=lambda n: (-rows[n], n))
            per_word.append(hits)
    order, seen_arch = [], {}

    def take(n):
        a = PROPS[n]["arch"]
        if n in order or seen_arch.get(a, 0) >= 3:
            return False
        seen_arch[a] = seen_arch.get(a, 0) + 1
        order.append(n)
        return True

    idx = [0] * len(per_word)
    while len(order) < limit and any(idx[i] < len(h) for i, h in enumerate(per_word)):
        for i, h in enumerate(per_word):
            while idx[i] < len(h):
                idx[i] += 1
                if take(h[idx[i] - 1]):
                    break
    for n in sorted(rows, key=lambda n: (-rows[n], n)):
        if len(order) >= limit:
            break
        take(n)
    return [info(n) for n in order[:limit]]


def categories():
    """[{category, count, examples}] sorted by count."""
    out = {}
    for n, pr in PROPS.items():
        d = out.setdefault(pr["cat"], {"category": pr["cat"], "count": 0, "examples": []})
        d["count"] += 1
        if pr["arch"] not in d["examples"] and len(d["examples"]) < 8:
            d["examples"].append(pr["arch"])
    return sorted(out.values(), key=lambda d: -d["count"])


# ---------------------------------------------------------------- sets
# A template places props in a room shell or on open ground. Positions are metres for the template's base size;
# variants scale the room (props keep their size) and add or drop pieces.
# Room: floor from y=-front to y=back, side walls at x=+-w/2, back wall at y=back. She stands at (0, 0);
# the default camera is at -y looking +y. Each placement: (prop, x, y, rot_z deg, name) or with z: (prop, x, y, rot, name, z).

def _room(w, d, h=2.8, back=None, walls=("back", "left", "right"), window=None, door=None):
    back = back if back is not None else d * 0.6
    front = back - d
    shell = [("floor", dict(type="box", at=[0, (back + front) / 2 - 1.5, -0.01], size=[w + 6, d + 6, 0.02]))]
    if "back" in walls:
        if window:
            shell.append(("back_wall", dict(type="window_wall", at=[0, back + 0.08, 0], w=w + 0.3, h=h, wx=window[0], ww=1.6, wh=1.4)))
        elif door is not None:
            shell.append(("back_wall", dict(type="door_wall", at=[0, back + 0.08, 0], w=w + 0.3, h=h)))
        else:
            shell.append(("back_wall", dict(type="box", at=[0, back + 0.08, h / 2], size=[w + 0.3, 0.15, h])))
    if "left" in walls:
        shell.append(("left_wall", dict(type="box", at=[-w / 2 - 0.08, (back + front) / 2 + 0.6, h / 2], size=[0.15, d - 1.2, h])))
    if "right" in walls:
        shell.append(("right_wall", dict(type="box", at=[w / 2 + 0.08, (back + front) / 2 + 0.6, h / 2], size=[0.15, d - 1.2, h])))
    return dict(kind="room", w=w, d=d, h=h, back=back, front=front, shell=shell)


def _ground(w, d, kind="ground"):
    return dict(kind=kind, w=w, d=d, h=0, back=d * 0.6, front=-d * 0.4,
                shell=[("ground", dict(type="box", at=[0, d * 0.1, -0.01], size=[w, d, 0.02]))])


T = {}   # template name -> dict(desc, tags, base(), items, marks, extra_busy, outdoor)


def template(name, desc, tags, base, items, marks=None, busy=(), outdoor=False):
    T[name] = dict(desc=desc, tags=tags, base=base, items=items, marks=marks or {}, busy=list(busy), outdoor=outdoor)


# ---- interiors (w, d, back): back wall at y=back; left wall x=-w/2; right wall x=+w/2
template("living_room", "Living room: sofa against the back wall facing the camera, coffee table, armchair, TV on the left wall, rug, lamp, plant, bookshelf.",
         "living room lounge home apartment sofa couch tv", lambda: _room(6.0, 6.0, back=2.6, window=(1.6,)), [
             ("sofa_3seat", 0, 2.1, 0, "sofa"), ("coffee_table_rect", 0, 1.0, 0, "coffee_table"), ("rug_large", 0, 1.1, 0, "rug"),
             ("armchair_club", 2.0, 0.9, -60, "armchair"), ("tv_55in", -2.7, 1.0, -90, "tv"), ("dresser_tv_stand", -2.75, 1.0, -90, "tv_stand"),
             ("lamp_floor", 1.4, 2.2, 0, "lamp"), ("plant_large", -2.4, 2.2, 0, "plant"), ("bookshelf_tall", 2.7, 1.9, 90, "bookshelf"),
             ("side_table_round", 1.3, 2.2, 0, "side_table")],
         marks={"sofa": [0, 1.4], "tv": [-1.6, 1.0], "window": [1.6, 2.0]},
         busy=[("ottoman_square", 1.0, 0.0, 0, "ottoman"), ("box_pile_small", -2.3, -0.8, 20, "boxes"), ("lamp_table", -1.2, 2.2, 0, "table_lamp")])
template("home_bedroom", "Bedroom: bed with its head on the back wall, nightstands with lamps, wardrobe on the left wall, dresser and mirror on the right, rug.",
         "bedroom bed sleep home", lambda: _room(5.5, 6.0, back=2.4, window=(1.8,)), [
             ("bed_double", -0.3, 1.35, 0, "bed"), ("dresser_nightstand_lamp", -1.35, 2.1, 0, "nightstand_l"),
             ("dresser_nightstand_lamp", 0.75, 2.1, 0, "nightstand_r"), ("wardrobe_double", -2.4, 0.0, 90, "wardrobe"),
             ("dresser_std", 2.45, 0.6, -90, "dresser"), ("mirror_standing", 2.4, -0.6, -90, "mirror"), ("rug_medium", -0.3, -0.1, 0, "rug")],
         marks={"bed": [-0.3, 0.1], "window": [1.8, 1.9], "mirror": [1.7, -0.6]},
         busy=[("suitcase_large", 1.6, 0.3, 30, "suitcase"), ("dining_chair_wood", 1.8, 1.8, 200, "chair"), ("box_pile_small", -2.0, -1.6, 0, "boxes")])
template("kitchen", "Kitchen: counters with sink and hob along the back wall, wall cabinets, fridge on the right, island in the middle with stools.",
         "kitchen cooking home cook", lambda: _room(5.5, 6.0, back=2.5), [
             ("counter_sink", -0.6, 2.15, 0, "counter_sink"), ("counter_hob", 0.6, 2.15, 0, "counter_hob"), ("counter_base", -1.8, 2.15, 0, "counter_l"),
             ("wall_cabinet_long", -0.6, 2.3, 0, "wall_cabinets"), ("fridge_std", 2.3, 2.1, 0, "fridge"), ("counter_long", 2.4, 0.6, -90, "counter_r"),
             ("counter_island", 0, 0.7, 0, "island"), ("stool_counter", -0.6, -0.05, 0, "stool_1"), ("stool_counter", 0.0, -0.05, 0, "stool_2"),
             ("stool_counter", 0.6, -0.05, 0, "stool_3")],
         marks={"island": [0, -0.4], "sink": [-0.6, 1.5], "fridge": [2.3, 1.3]},
         busy=[("microwave_std", 1.8, 2.15, 0, "microwave", 0.9), ("pot_stock", 0.5, 2.1, 0, "pot", 0.9), ("trash_can_office", -2.4, 1.0, 0, "bin")])
template("dining_room", "Dining room: long table with six chairs in the middle, sideboard on the back wall, chandelier, pictures.",
         "dining room dinner table family", lambda: _room(6.0, 6.0, back=2.6), [
             ("table_dining_large", 0, 0.8, 0, "table"), ("dining_chair_wood", -0.7, 0.2, 180, "chair_1"), ("dining_chair_wood", 0, 0.2, 180, "chair_2"),
             ("dining_chair_wood", 0.7, 0.2, 180, "chair_3"), ("dining_chair_wood", -0.7, 1.4, 0, "chair_4"), ("dining_chair_wood", 0, 1.4, 0, "chair_5"),
             ("dining_chair_wood", 0.7, 1.4, 0, "chair_6"), ("dresser_sideboard", 0, 2.35, 0, "sideboard"), ("lamp_chandelier", 0, 0.8, 0, "chandelier"),
             ("picture_large", -1.5, 2.5, 0, "picture"), ("plant_medium", 2.5, 2.2, 0, "plant")],
         marks={"head_of_table": [1.5, 0.8], "table_front": [0, -0.4]}, busy=[("dining_chair_highback", 1.45, 0.8, 90, "chair_head")])
template("home_office", "Home office: desk facing the camera with office chair and monitor, bookshelves on the back wall, filing cabinet, plant.",
         "home office study desk work from home", lambda: _room(5.0, 5.0, back=2.2, window=(-1.2,)), [
             ("desk_office", 0, 1.0, 180, "desk"), ("office_chair_mesh", 0, 1.6, 180, "chair"), ("monitor_wide", 0, 0.9, 180, "monitor", 0.75),
             ("bookshelf_wide", 1.2, 1.95, 0, "bookshelf"), ("dresser_filing_cabinet", -2.2, 1.5, 90, "filing"), ("plant_tree", -2.0, 1.9, 0, "plant"),
             ("lamp_desk", 0.5, 0.9, 200, "desk_lamp", 0.75)],
         marks={"desk": [0, 0.3], "behind_desk": [0, 1.6]}, busy=[("box_pile_small", 2.0, 0.0, 0, "boxes"), ("whiteboard_mobile", -1.6, 0.0, 70, "whiteboard")])
template("bathroom", "Bathroom: bathtub along the back wall, toilet and vanity with mirror on the right, shower in the left corner.",
         "bathroom bath toilet shower", lambda: _room(4.0, 4.5, back=1.9), [
             ("bathtub_std", 0.2, 1.45, 90, "bathtub"), ("toilet_std", 1.7, 0.4, -90, "toilet"), ("vanity_std", 1.65, -0.8, -90, "vanity"),
             ("shower_std", -1.5, 1.4, 0, "shower"), ("rug_small", 0, 0.5, 0, "mat")],
         marks={"center": [0, 0], "mirror": [1.0, -0.8]})
template("office", "Open-plan office: rows of desks with monitors and chairs, meeting table at the back, whiteboard, water cooler, plants.",
         "office work corporate desks open plan startup", lambda: _room(12.0, 10.0, back=5.0, window=(0,)), [
             *[("desk_office", x, y, 180, f"desk_{i}") for i, (x, y) in enumerate([(-3, 1), (-1.4, 1), (1.4, 1), (3, 1), (-3, -1.6), (-1.4, -1.6), (1.4, -1.6), (3, -1.6)])],
             *[("office_chair_task", x, y + 0.6, 180, f"chair_{i}") for i, (x, y) in enumerate([(-3, 1), (-1.4, 1), (1.4, 1), (3, 1), (-3, -1.6), (-1.4, -1.6), (1.4, -1.6), (3, -1.6)])],
             *[("monitor_std", x, y - 0.1, 180, f"monitor_{i}", 0.75) for i, (x, y) in enumerate([(-3, 1), (-1.4, 1), (1.4, 1), (3, 1), (-3, -1.6), (-1.4, -1.6), (1.4, -1.6), (3, -1.6)])],
             ("table_conference", 0, 3.6, 0, "meeting_table"), ("whiteboard_wall", -4.0, 4.95, 0, "whiteboard"), ("water_cooler_std", 5.6, 2.0, -90, "cooler"),
             ("plant_tall_tree", -5.5, 4.5, 0, "plant_1"), ("plant_tall_tree", 5.5, 4.5, 0, "plant_2"), ("shelving_metal", 5.7, -1.0, -90, "shelves")],
         marks={"aisle": [0, 0], "meeting": [0, 2.6], "desks": [-2.2, -0.2]},
         busy=[("printer_copier", -5.6, 1.0, 90, "copier"), ("box_pile_small", 4.6, -3.5, 0, "boxes"), ("dresser_filing_cabinet", -5.7, -1.5, 90, "filing")])
template("meeting_room", "Meeting room: long conference table with chairs, wall TV on the back wall, whiteboard on the left.",
         "meeting room conference boardroom office", lambda: _room(7.0, 7.0, back=3.0), [
             ("table_conference", 0, 1.2, 90, "table"), *[("office_chair_executive", sx * 1.05, 0.0 + k * 0.9, sx * -90, f"chair_{i}{k}")
                                                         for i, sx in enumerate((-1, 1)) for k in range(4)],
             ("tv_wall_large", 0, 2.95, 0, "screen"), ("whiteboard_wall", -3.45, 1.0, 90, "whiteboard"), ("plant_large", 3.0, 2.6, 0, "plant")],
         marks={"head": [0, -0.9], "screen": [0, 2.3]})
template("classroom", "Classroom: rows of school desks with chairs facing the board, teacher's desk at the front (back wall), chalkboard.",
         "classroom school class lesson students teacher", lambda: _room(9.0, 9.0, back=4.0, window=(0,)), [
             *[("school_desk_std", x, y, 0, f"desk_{i}_{j}") for i, x in enumerate((-2.4, -0.8, 0.8, 2.4)) for j, y in enumerate((-1.5, -0.2, 1.1))],
             *[("dining_chair_kids", x, y - 0.45, 0, f"chair_{i}_{j}") for i, x in enumerate((-2.4, -0.8, 0.8, 2.4)) for j, y in enumerate((-1.5, -0.2, 1.1))],
             ("whiteboard_chalkboard", 0, 3.95, 0, "board"), ("desk_small", 2.6, 2.9, 180, "teacher_desk"), ("globe_std", -3.8, 3.4, 0, "globe"),
             ("bookshelf_low", -4.2, 1.0, 90, "shelf")],
         marks={"front": [0, 3.0], "aisle": [0, -0.2], "teacher": [2.6, 3.4]})
template("cafe", "Cafe: counter at the back, small round tables with chairs, menu board, plants, pendant lamps.",
         "cafe coffee shop bistro", lambda: _room(9.0, 8.0, back=3.5, window=(0,)), [
             ("counter_bar", 1.0, 2.9, 0, "counter"), ("fridge_shop_glass", 3.6, 3.0, 0, "drinks_fridge"),
             *[("table_cafe", x, y, 0, f"table_{i}") for i, (x, y) in enumerate([(-3, 1.5), (-1.5, 1.5), (-3, -0.3), (-1.5, -0.3), (2.0, 0.2), (3.4, -1.0)])],
             *[("dining_chair_slim", x + dx, y, r, f"chair_{i}{k}") for i, (x, y) in enumerate([(-3, 1.5), (-1.5, 1.5), (-3, -0.3), (-1.5, -0.3), (2.0, 0.2), (3.4, -1.0)])
               for k, (dx, r) in enumerate(((-0.55, -90), (0.55, 90)))],
             ("whiteboard_noticeboard", 1.0, 3.45, 0, "menu"), *[("lamp_pendant", x, 1.2, 0, f"pendant_{i}") for i, x in enumerate((-3, -1.5, 2.0))],
             ("plant_large", -4.1, 3.1, 0, "plant")],
         marks={"counter": [1.0, 2.0], "table": [-1.5, 0.6], "door": [0, -2.5]},
         busy=[("box_pile_small", -4.0, -2.5, 0, "boxes"), ("bench_plain", 4.1, 1.5, -90, "bench")])
template("restaurant", "Restaurant dining room: square tables for two and four with chairs, bar along the right wall, chandeliers.",
         "restaurant dinner date dining fine dining", lambda: _room(12.0, 10.0, back=5.0), [
             *[("table_cafe_square", x, y, 0, f"table_{i}") for i, (x, y) in enumerate([(-4, 3), (-2, 3), (0, 3), (-4, 1), (-2, 1), (0, 1), (-4, -1), (-2, -1), (0, -1)])],
             *[("dining_chair_wood", x, y + dy, r, f"chair_{i}{k}") for i, (x, y) in enumerate([(-4, 3), (-2, 3), (0, 3), (-4, 1), (-2, 1), (0, 1), (-4, -1), (-2, -1), (0, -1)])
               for k, (dy, r) in enumerate(((0.55, 0), (-0.55, 180)))],
             ("counter_bar_long", 5.5, 1.5, -90, "bar"), *[("stool_bar_back", 4.6, 0.0 + k * 0.8, -90, f"barstool_{k}") for k in range(5)],
             ("shelving_low", 5.85, 1.5, -90, "bottles"), ("lamp_chandelier", -2, 1, 0, "chandelier_1"), ("plant_tall_tree", -5.5, 4.4, 0, "plant")],
         marks={"bar": [4.0, 1.5], "table": [-2, 0.2], "entrance": [0, -4]})
template("bar", "Bar / pub: long bar counter with stools, bottle shelves, high tables, pool table, jukebox.",
         "bar pub nightlife drinks tavern", lambda: _room(10.0, 9.0, back=4.0), [
             ("counter_bar_long", 0, 3.0, 0, "bar"), ("shelving_stocked", -1.0, 3.75, 0, "bottles_1"), ("shelving_stocked", 1.2, 3.75, 0, "bottles_2"),
             *[("stool_bar_back", -2.0 + k * 0.8, 2.2, 180, f"stool_{k}") for k in range(6)],
             *[("table_bistro_high", x, y, 0, f"high_table_{i}") for i, (x, y) in enumerate([(-3.5, 0.5), (-3.5, -1.5), (3.6, 0.6)])],
             ("pool_table_std", 1.5, -0.8, 90, "pool_table"), ("jukebox_std", -4.6, 3.3, 45, "jukebox"), ("lamp_pendant_low", 1.5, -0.8, 0, "pool_lamp")],
         marks={"bar": [0, 1.8], "pool": [1.5, 0.6], "door": [0, -3.5]})
template("nightclub", "Nightclub: DJ booth on a stage at the back, big speakers, lighting truss, open dance floor, bar on the left.",
         "nightclub club party dance rave dj", lambda: _room(14.0, 12.0, back=6.0), [
             ("platform_stage", 0, 4.4, 0, "stage"), ("dj_booth_std", 0, 4.4, 0, "dj", 0.6), ("speaker_stack", -2.6, 4.6, 0, "speaker_l", 0.6),
             ("speaker_stack", 2.6, 4.6, 0, "speaker_r", 0.6), ("stage_truss_std", 0, 3.2, 0, "truss"), ("counter_bar_long", -6.4, 0.5, 90, "bar"),
             *[("table_bistro_high", 5.5, y, 0, f"high_table_{i}") for i, y in enumerate((2, 0, -2))]],
         marks={"dance_floor": [0, 0.5], "dj": [0, 3.2], "bar": [-5.5, 0.5]})
template("gym", "Gym: treadmills along the back wall, weight benches, dumbbell rack, punching bag, exercise bikes, mats.",
         "gym fitness workout training", lambda: _room(14.0, 12.0, back=6.0, window=(0,)), [
             *[("treadmill_std", x, 5.0, 0, f"treadmill_{i}") for i, x in enumerate((-4, -3, -2, -1))],
             *[("exercise_bike_std", x, 5.2, 0, f"bike_{i}") for i, x in enumerate((1.5, 2.5, 3.5))],
             ("weight_bench_std", -3, 1.5, 0, "bench_1"), ("weight_bench_std", -0.5, 1.5, 0, "bench_2"), ("dumbbell_rack_std", 3.5, 2.0, 0, "dumbbells"),
             ("punching_bag_std", 5.5, 0, 0, "bag"), ("yoga_mat_gym_mat", -4.5, -2.0, 0, "mat_1"), ("yoga_mat_gym_mat", -3.0, -2.0, 0, "mat_2"),
             ("locker_bank5", 6.8, 3.5, -90, "lockers"), ("water_cooler_std", -6.8, 3.0, 90, "cooler")],
         marks={"weights": [-1.8, 0.5], "bag": [5.5, -0.8], "mats": [-3.8, -1.2]})
template("hospital_room", "Hospital room: bed with rails, IV stand and heart monitor beside it, visitor chair, curtain, cabinet.",
         "hospital room ward patient clinic medical", lambda: _room(5.5, 6.0, back=2.6, window=(1.8,)), [
             ("bed_hospital", -0.4, 1.4, 0, "bed"), ("iv_stand_std", 0.6, 1.9, 0, "iv"), ("medical_monitor_std", -1.4, 2.1, 0, "monitor"),
             ("armchair_slipper", 1.5, 0.6, -120, "visitor_chair"), ("curtain_wide", -2.7, 0.5, 90, "curtain"), ("medical_cabinet_std", 2.4, 2.3, 0, "cabinet")],
         marks={"bedside": [0.7, 0.8], "foot_of_bed": [-0.4, -0.2]}, busy=[("wheelchair_std", 2.2, -1.0, 30, "wheelchair"), ("gurney_std", -2.0, -1.4, 90, "gurney")])
template("waiting_room", "Waiting room: rows of chairs, reception desk at the back, plants, water cooler, TV on the wall.",
         "waiting room reception lobby clinic", lambda: _room(9.0, 8.0, back=3.5), [
             ("desk_reception", 0, 2.8, 180, "reception"), *[("dining_chair_slim", -3.0 + k * 0.5, 0.6, 180, f"chair_a{k}") for k in range(6)],
             *[("dining_chair_slim", -3.0 + k * 0.5, -0.8, 0, f"chair_b{k}") for k in range(6)], ("plant_large", 3.8, 3.0, 0, "plant"),
             ("water_cooler_std", 4.3, 1.0, -90, "cooler"), ("tv_wall", -2.0, 3.45, 0, "tv"), ("coffee_table_long", -1.8, -0.1, 0, "magazines")],
         marks={"reception": [0, 2.0], "seats": [-1.8, 0.0]})
template("library", "Library: tall bookshelves in rows, reading tables with chairs, librarian desk, globe.",
         "library books reading study quiet", lambda: _room(12.0, 11.0, back=5.0), [
             *[("bookshelf_library", x, y, 0, f"shelf_{i}_{j}") for i, x in enumerate((-4.5, -3.2, 3.2, 4.5)) for j, y in enumerate((2.0, 4.5))],
             *[("bookshelf_library", x, 4.8, 0, f"back_shelf_{i}") for i, x in enumerate((-1.2, 0, 1.2))],
             ("table_dining", 0, 1.0, 0, "reading_table"), *[("dining_chair_wood", sx * 0.5, 1.0 + sy * 0.6, 0 if sy > 0 else 180, f"chair_{i}{j}")
                                                             for i, sx in enumerate((-1, 1)) for j, sy in enumerate((-1, 1))],
             ("desk_reception", 0, -2.5, 0, "librarian_desk"), ("globe_std", 2.0, 1.0, 0, "globe")],
         marks={"aisle_l": [-3.85, 2.5], "aisle_r": [3.85, 2.5], "table": [0, 0.0]})
template("shop", "Clothing shop: clothes racks, display tables, checkout counter at the back, mirror, mannequin plinths.",
         "shop store boutique clothing retail fashion", lambda: _room(10.0, 9.0, back=4.0, window=(0,)), [
             ("counter_checkout", 2.5, 3.2, 0, "checkout"), *[("shelving_low", x, y, 0, f"rack_{i}") for i, (x, y) in enumerate([(-3, 1.5), (-3, -0.5), (3, 0.5)])],
             ("table_craft", 0, 1.0, 0, "display_table"), ("mirror_standing", -4.8, 2.5, 90, "mirror"), ("statue_small", -1.5, 3.4, 0, "mannequin_1"),
             ("statue_small", 0, 3.4, 0, "mannequin_2"), ("bookshelf_wide", 4.8, 2.5, -90, "shelf")],
         marks={"checkout": [2.5, 2.3], "racks": [-2, 0.5], "mirror": [-4.0, 2.5]})
template("supermarket", "Supermarket aisles: long stocked shelving rows, checkout counters at the front, shopping carts, fridges on the back wall.",
         "supermarket grocery store aisle shopping market", lambda: _room(16.0, 16.0, back=8.0), [
             *[("shelving_shop_aisle", x, y, 0, f"aisle_{i}_{j}") for i, x in enumerate((-4.5, -1.5, 1.5, 4.5)) for j, y in enumerate((1.5, 3.6, 5.7))],
             *[("fridge_shop_glass", -6 + k * 1.3, 7.6, 0, f"fridge_{k}") for k in range(10)],
             *[("counter_checkout", x, -2.5, 0, f"checkout_{i}") for i, x in enumerate((-4, -1, 2))],
             ("shopping_cart_std", 0, -1.0, 20, "cart_1"), ("shopping_cart_std", 3.2, 0.4, -10, "cart_2")],
         marks={"aisle": [0, 3.6], "checkout": [-1, -1.6], "entrance": [0, -5]})
template("warehouse", "Warehouse: tall stocked racks, pallets, crate stacks, forklift, loading dock at the back.",
         "warehouse storage depot industrial logistics", lambda: _room(20.0, 18.0, h=7.0, back=9.0), [
             *[("shelving_warehouse", x, y, 0, f"rack_{i}_{j}") for i, x in enumerate((-7, -3.5, 3.5, 7)) for j, y in enumerate((2, 5))],
             ("pallet_loaded", -1.0, 0.5, 10, "pallet_1"), ("pallet_half", 1.2, -0.5, -5, "pallet_2"), ("crate_stack_big", 0, 6.0, 0, "crates"),
             ("forklift_std", 2.0, 2.5, 30, "forklift"), ("platform_loading_dock", 0, 8.5, 0, "dock"), ("barrel_stack_row", -8.5, -3, 0, "barrels")],
         marks={"aisle": [0, 3], "dock": [0, 6.5], "pallets": [0, -1]})
template("garage", "Garage workshop: car in the middle, workbench and tool shelves on the back wall, tyres, barrels.",
         "garage workshop mechanic car repair", lambda: _room(8.0, 9.0, back=4.0), [
             ("car_sedan", 0, 1.0, 90, "car"), ("table_work", -1.5, 3.6, 0, "workbench"), ("shelving_stocked", 1.5, 3.7, 0, "shelves"),
             ("barrel_oil_drum", 3.5, 3.4, 0, "drum_1"), ("barrel_oil_drum", 3.5, 2.7, 0, "drum_2"), ("ladder_std", -3.8, 2.5, 90, "ladder")],
         marks={"car_side": [0, -0.6], "bench": [-1.5, 2.8]})
template("hotel_lobby", "Hotel lobby: reception desk, sofas and armchairs around coffee tables, columns, big plants, chandelier.",
         "hotel lobby reception foyer", lambda: _room(16.0, 14.0, h=4.5, back=7.0), [
             ("counter_reception", 0, 5.8, 0, "reception"), *[("column_classic", x, y, 0, f"column_{i}") for i, (x, y) in enumerate([(-4, 1), (4, 1), (-4, 5), (4, 5)])],
             ("sofa_3seat", -5.5, 0.5, 90, "sofa_l"), ("sofa_3seat", 5.5, 0.5, -90, "sofa_r"), ("coffee_table_rect", -4.6, 0.5, 90, "table_l"),
             ("coffee_table_rect", 4.6, 0.5, -90, "table_r"), ("armchair_wingback", -4.6, -1.0, 30, "armchair_l"), ("armchair_wingback", 4.6, -1.0, -30, "armchair_r"),
             ("plant_tall_tree", -7.0, 6.0, 0, "plant_l"), ("plant_tall_tree", 7.0, 6.0, 0, "plant_r"), ("lamp_chandelier_large", 0, 2.0, 0, "chandelier", 1.5)],
         marks={"reception": [0, 4.8], "center": [0, 1.5], "entrance": [0, -5]})
template("hotel_room", "Hotel room: king bed, nightstands, desk with chair, armchair by the window, TV on the wall, suitcase.",
         "hotel room travel trip", lambda: _room(6.0, 7.0, back=3.0, window=(1.8,)), [
             ("bed_king", -0.6, 1.8, 0, "bed"), ("dresser_nightstand_lamp", -1.85, 2.6, 0, "nightstand_l"), ("dresser_nightstand_lamp", 0.65, 2.6, 0, "nightstand_r"),
             ("desk_small", 2.65, 0.5, -90, "desk"), ("dining_chair_wood", 2.1, 0.5, 90, "desk_chair"), ("armchair_slipper", 2.2, 2.3, -150, "armchair"),
             ("tv_wall", -2.95, 0.2, 90, "tv"), ("suitcase_large", 1.0, -0.6, 20, "suitcase")],
         marks={"bed": [-0.6, 0.3], "window": [1.8, 2.4], "door": [0, -3]})
template("studio_apartment", "Studio apartment: bed in one corner, small kitchen counter along the back, sofa, small table, clothes rack.",
         "studio apartment flat small home student", lambda: _room(6.0, 6.0, back=2.6, window=(-1.5,)), [
             ("bed_double", -1.9, 1.5, 0, "bed"), ("counter_sink", 1.0, 2.3, 0, "kitchen_sink"), ("counter_hob", 2.2, 2.3, 0, "kitchen_hob"),
             ("fridge_mini", 2.7, 1.4, -90, "fridge"), ("sofa_2seat", 1.6, -0.6, 180, "sofa"), ("table_round_small", 0.5, 0.8, 0, "table"),
             ("dining_chair_wood", 0.5, 0.3, 180, "chair"), ("shelving_low", -2.8, -0.5, 90, "rack")],
         marks={"center": [0, 0], "bed": [-1.9, 0.2], "kitchen": [1.5, 1.6]}, busy=[("box_pile_small", -1.0, -1.8, 0, "boxes"), ("plant_medium", -0.6, 2.3, 0, "plant")])
template("photo_studio", "Photo studio: white backdrop wall, softbox lights on stands, apple boxes, stool, camera area.",
         "photo studio photoshoot shoot backdrop model", lambda: _room(8.0, 8.0, h=4.0, back=3.0, walls=("back",)), [
             ("spotlight_tall", -2.2, 0.5, 30, "light_l"), ("spotlight_tall", 2.2, 0.5, -30, "light_r"), ("stool_low", 0, 1.2, 0, "stool"),
             ("box_small", 1.2, 1.5, 0, "apple_box_1"), ("box_small", 1.5, 1.6, 15, "apple_box_2"), ("table_work", -3.2, -1.5, 90, "gear_table")],
         marks={"center": [0, 0.8], "backdrop": [0, 2.0]})
template("recording_studio", "Recording studio: mic stand in the middle, drum kit, amps, piano, speaker monitors, mixing desk.",
         "recording studio music band rehearsal", lambda: _room(8.0, 8.0, back=3.5), [
             ("mic_stand_std", 0, 0.8, 0, "mic"), ("drum_kit_std", -2.0, 2.6, 0, "drums"), ("amp_stack", 2.0, 3.0, 0, "amp_1"), ("amp_combo", 2.8, 2.6, -20, "amp_2"),
             ("piano_upright", 3.6, 0.6, -90, "piano"), ("desk_large", -2.5, -1.8, 0, "mixing_desk"), ("speaker_small", -3.0, -1.8, 0, "monitor_l", 0.75),
             ("speaker_small", -2.0, -1.8, 0, "monitor_r", 0.75), ("guitar_stand_std", 1.0, 2.8, 0, "guitar")],
         marks={"mic": [0, 0.3], "drums": [-2.0, 1.6]})
template("dance_studio", "Dance studio: mirror wall at the back, barre railing, open sprung floor, speakers.",
         "dance studio ballet rehearsal practice", lambda: _room(12.0, 10.0, back=5.0, window=(0,)), [
             ("mirror_wall", -3.0, 4.95, 0, "mirror_1"), ("mirror_wall", 0, 4.95, 0, "mirror_2"), ("mirror_wall", 3.0, 4.95, 0, "mirror_3"),
             ("railing_long", 0, 4.6, 0, "barre"), ("speaker_on_stand", -5.4, 3.5, 30, "speaker_l"), ("speaker_on_stand", 5.4, 3.5, -30, "speaker_r"),
             ("bench_long", -5.7, 0, 90, "bench")],
         marks={"center": [0, 1.5], "barre": [0, 3.9]})
template("martial_arts_dojo", "Martial arts dojo: open mat floor, punching bags on the right, weapon rack and bench on the left, shrine board.",
         "dojo martial arts karate training", lambda: _room(12.0, 12.0, back=5.0), [
             ("yoga_mat_gym_mat", 0, 1.0, 0, "mat_1"), ("yoga_mat_gym_mat", 1.2, 1.0, 0, "mat_2"), ("yoga_mat_gym_mat", -1.2, 1.0, 0, "mat_3"),
             *[("punching_bag_std", 5.0, y, 0, f"bag_{i}") for i, y in enumerate((-1.0, 1.0, 3.0))], ("bench_long", -5.6, 1.0, 90, "bench"),
             ("shelving_low", -5.6, 3.5, 90, "weapon_rack"), ("picture_large", 0, 4.95, 0, "shrine")],
         marks={"center": [0, 0.5], "bags": [4.0, 1.0]})
template("church", "Church interior: rows of pews facing an altar platform at the back, lectern, columns.",
         "church chapel wedding funeral pews", lambda: _room(14.0, 18.0, h=8.0, back=10.0), [
             *[("bench_church_pew", sx * 2.5, y, 180, f"pew_{i}_{j}") for i, sx in enumerate((-1, 1)) for j, y in enumerate((-2, -0.6, 0.8, 2.2, 3.6, 5.0))],
             ("platform_stage", 0, 8.0, 0, "altar_platform"), ("table_dining", 0, 8.4, 0, "altar", 0.6), ("lectern_std", -2.0, 7.4, 180, "lectern", 0.6),
             *[("column_tall", sx * 5.5, y, 0, f"column_{i}_{j}") for i, sx in enumerate((-1, 1)) for j, y in enumerate((0, 4, 8))]],
         marks={"aisle": [0, 1.0], "altar": [0, 6.8], "front_pew": [0, 4.2]})
template("courtroom", "Courtroom: judge's raised bench at the back, witness stand, two lawyer tables, rows of public benches.",
         "courtroom court trial judge law", lambda: _room(14.0, 14.0, h=5.0, back=7.0), [
             ("platform_riser", 0, 5.8, 0, "judge_riser"), ("counter_reception", 0, 5.6, 0, "judge_bench", 0.4), ("office_chair_executive", 0, 6.3, 180, "judge_chair", 0.4),
             ("lectern_std", 2.5, 4.5, -30, "witness_stand"), ("table_dining", -2.5, 2.5, 0, "table_l"), ("table_dining", 2.5, 2.5, 0, "table_r"),
             *[("bench_long", sx * 3.0, y, 180, f"public_{i}_{j}") for i, sx in enumerate((-1, 1)) for j, y in enumerate((-1.5, -0.2))], ("flag_pole_small", -2.0, 6.5, 0, "flag")],
         marks={"aisle": [0, 0.5], "witness": [2.5, 3.8], "judge": [0, 4.6]})
template("police_station", "Police station office: desks with monitors, holding cell bars on the right, filing cabinets, noticeboard.",
         "police station precinct cops detective office", lambda: _room(12.0, 10.0, back=5.0), [
             *[("desk_office", x, y, 180, f"desk_{i}") for i, (x, y) in enumerate([(-3.5, 1.5), (-1.0, 1.5), (-3.5, -1.0), (-1.0, -1.0)])],
             *[("office_chair_task", x, y + 0.6, 180, f"chair_{i}") for i, (x, y) in enumerate([(-3.5, 1.5), (-1.0, 1.5), (-3.5, -1.0), (-1.0, -1.0)])],
             ("fence_tall_chainlink", 3.5, 2.0, 90, "cell_bars"), ("bench_plain", 5.2, 2.0, -90, "cell_bench"), ("dresser_filing_cabinet", -5.7, 3.5, 90, "filing_1"),
             ("dresser_filing_cabinet", -5.7, 3.0, 90, "filing_2"), ("whiteboard_noticeboard", -2.0, 4.95, 0, "board")],
         marks={"desks": [-2.2, 0.3], "cell": [5.0, 1.0]})
template("lab", "Science lab: long benches with stools, fume cupboard on the back wall, shelves, sinks.",
         "lab laboratory science research chemistry", lambda: _room(10.0, 9.0, back=4.0), [
             *[("counter_long", x, y, 0, f"bench_{i}_{j}") for i, x in enumerate((-2.2, 2.2)) for j, y in enumerate((0, 2))],
             *[("stool_drafting", x + dx, y - 0.6, 0, f"stool_{i}_{j}{k}") for i, x in enumerate((-2.2, 2.2)) for j, y in enumerate((0, 2)) for k, dx in enumerate((-0.6, 0.6))],
             ("wardrobe_triple", 0, 3.65, 0, "fume_cupboard"), ("counter_sink", -4.4, 3.6, 0, "sink"), ("shelving_stocked", 4.6, 3.0, -90, "shelves")],
         marks={"aisle": [0, 1.0], "front": [0, -1.5]})
template("server_room", "Server room: rows of server racks with a cold aisle between them.",
         "server room data center datacenter computers it", lambda: _room(10.0, 10.0, back=5.0), [
             *[("server_rack_std", x, y, 90 if x < 0 else -90, f"rack_{i}_{j}") for i, x in enumerate((-1.2, 1.2)) for j, y in enumerate(([-1.2 + k * 0.62 for k in range(9)]))],
             ("desk_small", -4.0, -2.5, 90, "console"), ("office_chair_task", -3.4, -2.5, -90, "chair")],
         marks={"aisle": [0, 1.0], "end": [0, -2.0]})
template("locker_room", "Locker room: lockers along both side walls, benches down the middle, shower stalls at the back.",
         "locker room changing room team sports", lambda: _room(8.0, 10.0, back=5.0), [
             *[("locker_bank5", sx * 3.7, y, -90 * sx, f"lockers_{i}_{j}") for i, sx in enumerate((-1, 1)) for j, y in enumerate((-1.5, 0.0, 1.5, 3.0))],
             ("bench_locker_room", 0, 0.5, 90, "bench_1"), ("bench_locker_room", 0, 3.0, 90, "bench_2"), *[("shower_std", x, 4.4, 0, f"shower_{i}") for i, x in enumerate((-1.2, 0, 1.2))]],
         marks={"center": [-1.2, 1.0]})
template("laundromat", "Laundromat: rows of washing machines along the back and right, folding table, chairs.",
         "laundromat laundry launderette washing", lambda: _room(8.0, 7.0, back=3.0), [
             *[("washing_machine_laundromat", -3.0 + k * 0.75, 2.6, 0, f"washer_{k}") for k in range(8)],
             *[("washing_machine_stacked", 3.6, 1.5 - k * 0.75, -90, f"dryer_{k}") for k in range(4)], ("table_folding", 0, 0.5, 0, "folding_table"),
             *[("folding_chair_std", -3.5 + k * 0.55, -1.0, 90, f"chair_{k}") for k in range(3)]],
         marks={"center": [0, -0.4], "machines": [-1.0, 1.8]})
template("barbershop", "Barbershop / salon: chairs facing a long mirror wall, counter, waiting bench.",
         "barbershop barber salon hairdresser", lambda: _room(8.0, 7.0, back=3.0), [
             *[("office_chair_executive", x, 2.0, 0, f"chair_{i}") for i, x in enumerate((-2.4, -0.8, 0.8, 2.4))], ("mirror_wall", -1.6, 2.95, 0, "mirror_1"),
             ("mirror_wall", 1.6, 2.95, 0, "mirror_2"), ("counter_long", 0, 2.7, 0, "counter"), ("bench_plain", -3.6, -0.5, 90, "waiting_bench")],
         marks={"chairs": [0, 1.2], "door": [0, -3]})
# ---- outdoor
template("city_street", "City street: sidewalk at x 0, road on the right, building fronts on the left, lamp posts, parked cars, bench, trash can.",
         "street city town road sidewalk urban downtown", lambda: _ground(24.0, 30.0), [
             ("building_5floor", -9.5, 4.0, 0, "building_1"), ("shop_front_std", -7.5, -4.0, 0, "shop_1"), ("building_3floor", -9.5, -12.0, 0, "building_2"),
             ("road_sign_square", 1.4, 3.0, 0, "sign"), *[("street_lamp_classic", 1.6, y, 0, f"lamp_{i}") for i, y in enumerate((-8, 0, 8))],
             ("car_sedan", 3.5, 4.0, 0, "car_1"), ("car_suv", 3.5, -3.0, 180, "car_2"), ("van_delivery", 7.0, 10.0, 180, "van"),
             ("bench_park", -2.0, -1.0, 90, "bench"), ("trash_can_std", 1.2, -2.0, 0, "bin"), ("hydrant_std", 1.2, 6.0, 0, "hydrant"),
             ("curb_std", 1.7, 0, 90, "curb")],
         marks={"sidewalk": [0, 0], "road": [5.0, 0], "shop_door": [-4.8, -4.0]}, outdoor=True,
         busy=[("traffic_light_post", 1.5, 12.0, 0, "traffic_light"), ("newsstand_std", -1.5, 4.0, 0, "newsstand"), ("bike_rack_5", -1.5, -6.0, 90, "bike_rack"),
               ("scooter_std", 1.0, 9.0, 30, "scooter")])
template("alley", "Back alley: narrow lane between two tall walls, dumpsters, crates, barrels, fire escape ladder.",
         "alley alleyway backstreet chase", lambda: _ground(10.0, 24.0), [
             ("building_narrow", -4.0, 2.0, 90, "wall_l"), ("building_narrow", 4.0, 2.0, -90, "wall_r"), ("dumpster_std", -1.8, 3.0, 90, "dumpster"),
             ("crate_stack_std", 1.8, 5.0, 0, "crates"), ("barrel_oil_drum", 1.9, 1.0, 0, "barrel"), ("trash_can_wheelie", -1.8, -1.0, 0, "bin"),
             ("ladder_std", 1.9, 7.5, -90, "ladder"), ("box_pile_small", -1.6, 7.0, 0, "boxes")],
         marks={"center": [0, 0], "far": [0, 8]}, outdoor=True)
template("park", "City park: path, trees, benches, lamp posts, fountain in the middle, bushes, trash can.",
         "park garden green trees outdoor city park", lambda: _ground(30.0, 30.0), [
             ("fountain_medium", 0, 6.0, 0, "fountain"), *[("tree_oak", x, y, 0, f"tree_{i}") for i, (x, y) in enumerate([(-6, 2), (6, 3), (-7, 10), (7, 11), (-4, -6), (5, -7)])],
             ("bench_park", -2.5, 2.0, 60, "bench_1"), ("bench_park", 2.5, 2.0, -60, "bench_2"), ("street_lamp_classic", -2.0, 4.0, 0, "lamp_1"),
             ("street_lamp_classic", 2.0, 8.0, 0, "lamp_2"), ("bush_hedge", -6, 6, 90, "hedge"), ("trash_can_std", 3.2, 1.0, 0, "bin"), ("bush_round", 4.0, -2.0, 0, "bush")],
         marks={"path": [0, 0], "fountain": [0, 3.5], "bench": [-2.0, 1.4]}, outdoor=True,
         busy=[("bicycle_std", -3.5, 0.5, 70, "bicycle"), ("food_cart_std", 4.5, 5.0, -90, "food_cart"), ("stroller_std", 1.2, -1.0, 20, "stroller")])
template("playground", "Playground: swing set, slide, seesaw, benches for parents, trees and a fence.",
         "playground kids children park swings", lambda: _ground(24.0, 24.0), [
             ("swing_set_std", -3.0, 4.0, 0, "swings"), ("slide_std", 3.0, 4.0, 0, "slide"), ("seesaw_std", 0, 1.5, 90, "seesaw"),
             ("bench_park", -5.0, -1.0, 90, "bench"), ("fence_long_picket", 0, 9.0, 0, "fence"), ("tree_oak", 7.0, 7.0, 0, "tree_1"), ("tree_small", -7.0, 8.0, 0, "tree_2"),
             ("trash_can_std", -5.0, 1.0, 0, "bin")],
         marks={"swings": [-3.0, 2.5], "slide": [3.0, 2.2], "center": [0, 0]}, outdoor=True)
template("beach", "Beach: open sand, sun loungers with umbrellas, palm trees, a lifeguard platform, beach ball.",
         "beach sea ocean sand summer holiday vacation", lambda: _ground(40.0, 30.0), [
             *[("sun_lounger_std", x, 3.0, 0, f"lounger_{i}") for i, x in enumerate((-4, -2, 2, 4))], *[("umbrella_beach", x, 4.2, 0, f"umbrella_{i}") for i, x in enumerate((-3, 3))],
             ("tree_palm", -8.0, 6.0, 0, "palm_1"), ("tree_palm_short", 9.0, 4.0, 0, "palm_2"), ("platform_riser", 7.0, 9.0, 0, "lifeguard_post"),
             ("ball_beach", 1.0, 0.5, 0, "ball"), ("rock_cluster", -10.0, 12.0, 0, "rocks")],
         marks={"shore": [0, 10], "loungers": [0, 1.8], "center": [0, 0]}, outdoor=True)
template("forest", "Forest clearing: tall pines and oaks all around, fallen log, stumps, rocks, bushes.",
         "forest woods clearing trees nature hike", lambda: _ground(40.0, 40.0), [
             *[("tree_pine", x, y, 0, f"pine_{i}") for i, (x, y) in enumerate([(-7, 3), (-9, 9), (8, 5), (10, 12), (-4, 13), (3, 15), (-12, -2), (12, -1)])],
             *[("tree_oak", x, y, 0, f"oak_{i}") for i, (x, y) in enumerate([(-6, -6), (7, -7), (0, 18)])], ("log_big", 2.0, 4.0, 30, "log"),
             ("stump_std", -2.5, 2.5, 0, "stump"), ("rock_cluster", 4.5, -1.5, 0, "rocks"), *[("bush_round", x, y, 0, f"bush_{i}") for i, (x, y) in enumerate([(-4, 6), (5, 9), (-3, -3)])]],
         marks={"clearing": [0, 0], "log": [2.0, 3.0]}, outdoor=True, busy=[("tent_dome", -1.5, 7.0, 10, "tent"), ("campfire_std", 0.5, 5.0, 0, "campfire")])
template("campsite", "Campsite: two tents, campfire ring with logs to sit on, trees around, backpacks.",
         "campsite camping tent campfire outdoors", lambda: _ground(30.0, 30.0), [
             ("tent_dome", -3.0, 4.0, 20, "tent_1"), ("tent_large", 3.5, 5.0, -15, "tent_2"), ("campfire_std", 0, 1.5, 0, "campfire"),
             ("log_short", -1.4, 1.5, 90, "seat_log_1"), ("log_short", 1.4, 1.5, 90, "seat_log_2"), ("backpack_std", -2.0, 2.5, 30, "backpack"),
             *[("tree_pine", x, y, 0, f"pine_{i}") for i, (x, y) in enumerate([(-8, 6), (8, 8), (-6, 12), (5, 13)])]],
         marks={"fire": [0, 0.5], "tents": [0, 4.0]}, outdoor=True)
template("rooftop", "City rooftop: low parapet walls, water tank, AC units, antenna, skyline buildings beyond.",
         "rooftop roof city skyline night", lambda: _ground(16.0, 16.0), [
             ("wall_low", 0, 7.0, 0, "parapet_back"), ("wall_low", -7.0, 1.0, 90, "parapet_l"), ("wall_low", 7.0, 1.0, 90, "parapet_r"),
             ("barrel_plastic", 4.5, 5.0, 0, "water_tank"), ("box_large", -4.0, 4.5, 0, "ac_unit_1"), ("box_large", -3.0, 4.5, 0, "ac_unit_2"),
             ("flag_pole_small", 5.5, -2.0, 0, "antenna"), ("building_tower", -14.0, 30.0, 0, "skyline_1"), ("building_tower", 12.0, 40.0, 0, "skyline_2"),
             ("building_5floor", 0, 26.0, 0, "skyline_3")],
         marks={"edge": [0, 5.5], "center": [0, 0]}, outdoor=True)
template("parking_lot", "Parking lot: rows of parked cars, lamp posts, a shopping cart, a van, curbs.",
         "parking lot car park parking", lambda: _ground(30.0, 30.0), [
             *[(["car_sedan", "car_suv", "car_hatchback", "car_compact"][i % 4], -7.5 + i * 2.5, 5.0, 0, f"car_a{i}") for i in range(7)],
             *[(["car_suv", "car_sedan", "van_minivan", "car_wagon"][i % 4], -7.5 + i * 2.5, -4.0, 180, f"car_b{i}") for i in range(7)],
             ("street_lamp_modern", -9.0, 0, 0, "lamp_1"), ("street_lamp_modern", 9.0, 0, 0, "lamp_2"), ("shopping_cart_std", 1.5, 1.5, 40, "cart")],
         marks={"lane": [0, 0.5], "car": [-2.5, 3.0]}, outdoor=True)
template("gas_station", "Gas station: canopy on columns over pump islands, a car at the pump, kiosk shop at the back.",
         "gas station petrol station fuel garage", lambda: _ground(30.0, 30.0), [
             *[("column_concrete", x, y, 0, f"canopy_post_{i}") for i, (x, y) in enumerate([(-5, 1), (5, 1), (-5, 7), (5, 7)])],
             ("platform_riser", -2.5, 4.0, 90, "pump_island_1"), ("platform_riser", 2.5, 4.0, 90, "pump_island_2"), ("vending_machine_slim", -2.5, 4.0, 0, "pump_1", 0.4),
             ("vending_machine_slim", 2.5, 4.0, 0, "pump_2", 0.4), ("car_sedan", 0, 4.0, 0, "car"), ("shop_front_wide", 0, 13.0, 0, "shop")],
         marks={"pump": [-1.4, 3.0], "shop": [0, 10.0]}, outdoor=True)
template("bus_stop", "Bus stop on a street: bus shelter, road sign, bench, lamp post, a bus pulling in.",
         "bus stop transport commute street", lambda: _ground(24.0, 24.0), [
             ("bus_shelter_std", -1.0, 1.5, 0, "shelter"), ("road_sign_round", 1.4, 1.5, 0, "stop_sign"), ("street_lamp_classic", -3.5, 1.0, 0, "lamp"),
             ("bus_city", 4.0, 6.0, 0, "bus"), ("trash_can_std", 1.0, 0.5, 0, "bin"), ("building_3floor", -7.0, 8.0, 0, "building")],
         marks={"stop": [0, 0.5], "road": [4.0, 0]}, outdoor=True)
template("subway_platform", "Subway platform: long platform with columns, benches, a train car waiting at the edge, stairs up.",
         "subway metro platform station train underground", lambda: _room(12.0, 24.0, h=4.0, back=10.0, walls=("back", "left")), [
             ("platform_loading_dock", -1.5, 1.0, 90, "platform_edge"), *[("column_concrete", 1.0, y, 0, f"column_{i}") for i, y in enumerate((-6, -1, 4, 9))],
             *[("bench_long", -3.5, y, 90, f"bench_{i}") for i, y in enumerate((-4, 2, 7))], ("bus_city", 4.0, 2.0, 0, "train_car"),
             ("stairs_long", -4.0, 8.0, 0, "stairs"), ("vending_machine_std", -5.5, -1.0, 90, "vending")],
         marks={"platform": [0, 0], "train_door": [2.3, 2.0]}, outdoor=False)
template("airport_gate", "Airport gate: rows of seats, gate desk, big window wall, suitcases, departure screens.",
         "airport gate terminal travel flight departures", lambda: _room(16.0, 14.0, h=4.0, back=7.0, window=(0,)), [
             *[("bench_long", x, y, 0 if y > 0 else 180, f"seats_{i}_{j}") for i, x in enumerate((-4, 0, 4)) for j, y in enumerate((-1.0, 2.0))],
             ("counter_checkout", 5.5, 5.5, 0, "gate_desk"), ("tv_wall_large", -5.0, 6.95, 0, "departures"), ("suitcase_large", -1.0, 0.5, 30, "suitcase_1"),
             ("suitcase_carry_on", 1.3, 0.4, -10, "suitcase_2"), ("plant_large", 7.0, 1.0, 0, "plant")],
         marks={"seats": [0, 0.5], "gate": [5.5, 4.5], "window": [0, 6.0]})
template("train_interior", "Train carriage interior: seats in pairs either side of a centre aisle, windows.",
         "train carriage interior railway commuter", lambda: _room(3.0, 16.0, h=2.4, back=8.0), [
             *[("dining_chair_highback", sx * 0.9, y, 180, f"seat_{i}_{j}") for i, sx in enumerate((-1, 1)) for j, y in enumerate(([-5 + k * 1.2 for k in range(10)]))]],
         marks={"aisle": [0, 0]})
template("construction_site", "Construction site: scaffolding, shipping container office, pallets, sandbags, traffic cones, barriers, ladder.",
         "construction site building site workers", lambda: _ground(30.0, 30.0), [
             ("scaffold_std", -4.0, 6.0, 0, "scaffold"), ("shipping_container_20ft", 6.0, 6.0, 90, "site_office"), ("pallet_loaded", 0, 4.0, 10, "pallet_1"),
             ("pallet_half", 1.5, 4.5, -20, "pallet_2"), ("sandbags_low", -1.0, -1.0, 0, "sandbags"), *[("traffic_cone_std", -3 + k * 1.2, -2.5, 0, f"cone_{k}") for k in range(5)],
             ("barrier_jersey", 4.0, -2.5, 0, "barrier"), ("ladder_std", -4.0, 4.5, 0, "ladder"), ("fence_tall_chainlink", 0, 12.0, 0, "fence")],
         marks={"center": [0, 1.0], "office": [4.5, 5.0]}, outdoor=True)
template("farm", "Farmyard: barn (big shed), hay bales, fence, a well, trees, a tractor-sized truck.",
         "farm barn countryside rural village", lambda: _ground(36.0, 36.0), [
             ("shed_large", -6.0, 9.0, 0, "barn"), ("hay_bale_round", 2.0, 5.0, 0, "hay_1"), ("hay_bale_square", 3.5, 4.0, 20, "hay_2"),
             ("fence_rail", 0, 12.0, 0, "fence_back"), ("fence_rail", 8.0, 2.0, 90, "fence_side"), ("well_std", -2.0, 2.0, 0, "well"),
             ("tree_large", 10.0, 10.0, 0, "tree"), ("pickup_truck_std", 5.0, 8.0, 60, "truck")],
         marks={"yard": [0, 0], "barn": [-6.0, 6.0]}, outdoor=True)
template("desert_road", "Desert road: straight road, cacti, rocks, a road sign, a lone car.",
         "desert road highway western nevada", lambda: _ground(40.0, 60.0), [
             ("curb_std", 3.0, 0, 90, "road_edge_l"), *[("cactus_std", x, y, 0, f"cactus_{i}") for i, (x, y) in enumerate([(-5, 4), (-9, 12), (12, 8), (-6, -6)])],
             *[("rock_boulder", x, y, 0, f"rock_{i}") for i, (x, y) in enumerate([(-12, 20), (14, 25), (9, -4)])], ("road_sign_tall", 2.5, 6.0, 0, "sign"),
             ("car_sedan", 5.0, 14.0, 180, "car")],
         marks={"roadside": [1.5, 0], "road": [5.0, 0]}, outdoor=True)
template("plaza", "Town plaza: fountain in the centre, statue, benches, cafe tables with umbrellas, lamp posts, buildings around.",
         "plaza square piazza town square european", lambda: _ground(36.0, 36.0), [
             ("fountain_large", 0, 8.0, 0, "fountain"), ("statue_tall", 8.0, 10.0, 0, "statue"), *[("bench_park", x, y, r, f"bench_{i}") for i, (x, y, r) in enumerate([(-4, 4, 45), (4, 4, -45)])],
             *[("table_cafe", x, y, 0, f"cafe_table_{i}") for i, (x, y) in enumerate([(-9, 2), (-9, 5), (-7, 3.5)])], *[("umbrella_patio", x, y, 0, f"umbrella_{i}") for i, (x, y) in enumerate([(-9, 2), (-9, 5), (-7, 3.5)])],
             ("building_3floor", -14.0, 6.0, 90, "building_l"), ("building_5floor", 0, 20.0, 0, "building_back"), ("building_3floor", 14.0, 6.0, -90, "building_r"),
             *[("street_lamp_double", x, y, 0, f"lamp_{i}") for i, (x, y) in enumerate([(-5, 10), (5, 10)])]],
         marks={"center": [0, 3.0], "fountain": [0, 5.0], "cafe": [-8, 3.5]}, outdoor=True)
template("market", "Open-air market: rows of market stalls, crates of produce, food cart, people space between.",
         "market street market bazaar stalls food", lambda: _ground(30.0, 30.0), [
             *[("market_stall_std", sx * 3.0, y, -90 * sx, f"stall_{i}_{j}") for i, sx in enumerate((-1, 1)) for j, y in enumerate((-3, 0.5, 4, 7.5))],
             *[("open_crate_std", sx * 2.0, y, 0, f"crate_{i}_{j}") for i, sx in enumerate((-1, 1)) for j, y in enumerate((-1.5, 2.2, 5.8))], ("food_cart_std", 0, 10.0, 0, "food_cart")],
         marks={"aisle": [0, 0], "end": [0, 9.0]}, outdoor=True)
template("tennis_court", "Tennis court: net across the middle, fences behind, umpire chair, benches.",
         "tennis court sport match", lambda: _ground(24.0, 40.0), [
             ("sport_net_tennis", 0, 6.0, 0, "net"), ("fence_tall_chainlink", 0, 18.0, 0, "fence_back"), ("stool_drafting", 6.0, 6.0, -90, "umpire_chair"),
             ("bench_plain", -7.0, 6.0, 90, "bench")],
         marks={"baseline": [0, -5.0], "net": [0, 4.5]}, outdoor=True)
template("basketball_court", "Outdoor basketball court: hoop at the back, chain-link fence, bench, ball.",
         "basketball court streetball hoops", lambda: _ground(20.0, 24.0), [
             ("basketball_hoop_std", 0, 8.0, 0, "hoop"), ("fence_tall_chainlink", 0, 10.0, 0, "fence_back"), ("fence_tall_chainlink", -9.5, 2.0, 90, "fence_l"),
             ("bench_plain", 8.0, 2.0, -90, "bench"), ("ball_basketball", 1.0, 1.0, 0, "ball")],
         marks={"key": [0, 5.0], "three_point": [0, 1.5]}, outdoor=True)
template("football_pitch", "Football pitch: goal at the back, corner flags, bench, balls.",
         "football soccer pitch field sport", lambda: _ground(40.0, 50.0), [
             ("goal_full", 0, 16.0, 0, "goal"), ("flag_pole_small", -15.0, 16.0, 0, "corner_l"), ("flag_pole_small", 15.0, 16.0, 0, "corner_r"),
             ("bench_long", -14.0, 0, 90, "bench"), ("ball_football", 0, 0.5, 0, "ball")],
         marks={"penalty_spot": [0, 5.0], "center": [0, 0]}, outdoor=True)
template("boxing_gym", "Boxing gym: ring in the middle, heavy bags, benches, lockers.",
         "boxing gym fight ring training", lambda: _room(16.0, 14.0, h=4.5, back=7.0), [
             ("boxing_ring_std", 0, 3.0, 0, "ring"), *[("punching_bag_std", 6.0, y, 0, f"bag_{i}") for i, y in enumerate((0, 2, 4))],
             ("bench_long", -6.5, 2.0, 90, "bench"), ("locker_bank5", -7.5, 5.0, 90, "lockers")],
         marks={"ring_center": [0, 3.0], "ring_side": [0, -0.2], "bags": [5.0, 2.0]})
template("skatepark", "Skatepark: quarter pipes, ramps, rails, benches, graffiti wall.",
         "skatepark skate skateboard ramps", lambda: _ground(30.0, 30.0), [
             ("skate_ramp_std", 0, 9.0, 0, "quarter_pipe"), ("ramp_wide", -5.0, 3.0, 90, "ramp"), ("railing_std", 4.0, 3.0, 90, "rail"),
             ("wall_tall", 0, 12.0, 0, "graffiti_wall"), ("bench_plain", -8.0, -2.0, 90, "bench")],
         marks={"center": [0, 2.0]}, outdoor=True)
template("pool_deck", "Swimming pool deck: sun loungers along the side, umbrellas, palm trees, pool edge.",
         "pool swimming pool deck resort hotel summer", lambda: _ground(24.0, 24.0), [
             ("platform_podium", 0, 7.0, 0, "pool_edge"), *[("sun_lounger_std", x, 2.0, 0, f"lounger_{i}") for i, x in enumerate((-5, -3, -1, 3, 5))],
             *[("umbrella_patio", x, 3.2, 0, f"umbrella_{i}") for i, x in enumerate((-4, 4))], ("tree_palm", -8.0, 6.0, 0, "palm_1"), ("tree_palm", 8.0, 6.0, 0, "palm_2")],
         marks={"poolside": [0, 5.0], "loungers": [0, 0.8]}, outdoor=True)
template("concert_stage", "Outdoor concert stage: big stage with truss, speaker stacks, drum kit, mic stands, open crowd area.",
         "concert stage festival gig live music show", lambda: _ground(40.0, 40.0), [
             ("platform_large_stage", 0, 10.0, 0, "stage"), ("stage_truss_std", 0, 11.5, 0, "truss", 1.0), ("drum_kit_std", 0, 11.0, 0, "drums", 1.0),
             *[("mic_stand_std", x, 9.0, 0, f"mic_{i}", 1.0) for i, x in enumerate((-2, 0, 2))], ("speaker_stack", -5.0, 9.5, 0, "speakers_l", 1.0),
             ("speaker_stack", 5.0, 9.5, 0, "speakers_r", 1.0), ("barrier_police", 0, 6.5, 0, "crowd_barrier")],
         marks={"crowd": [0, 2.0], "stage_front": [0, 9.0]}, outdoor=True)
template("graveyard", "Graveyard: rows of headstones, a stone wall, an old tree, iron gate.",
         "graveyard cemetery funeral horror", lambda: _ground(30.0, 30.0), [
             *[("box_tall", x, y, 0, f"headstone_{i}_{j}") for i, x in enumerate((-4, -2, 2, 4)) for j, y in enumerate((3, 6, 9))],
             ("wall_garden", 0, 13.0, 0, "stone_wall"), ("tree_dead", 7.0, 8.0, 0, "tree"), ("gate_std", 0, -3.0, 0, "gate")],
         marks={"path": [0, 1.5], "grave": [-2.0, 5.0]}, outdoor=True)
template("village_square", "Village square: small houses around a well, a market stall, a cart, trees.",
         "village square medieval old town rural", lambda: _ground(36.0, 36.0), [
             ("house_cottage", -9.0, 8.0, 20, "house_1"), ("house_cottage", 0, 14.0, 0, "house_2"), ("house_bungalow", 10.0, 9.0, -25, "house_3"),
             ("well_std", 0, 4.0, 0, "well"), ("market_stall_small", -4.0, 2.0, 60, "stall"), ("food_cart_std", 5.0, 2.0, -30, "cart"),
             ("tree_oak", -12.0, -2.0, 0, "tree_1"), ("tree_oak", 12.0, -3.0, 0, "tree_2")],
         marks={"center": [0, 1.0], "well": [0, 2.5]}, outdoor=True)
template("suburban_street", "Suburban street: houses with fences and gardens on the left, road on the right, parked car, mailbox, trees.",
         "suburb suburban neighborhood houses street home", lambda: _ground(30.0, 40.0), [
             ("house_two_storey", -10.0, 8.0, 0, "house_1"), ("house_bungalow", -10.0, -6.0, 0, "house_2"), ("fence_long_picket", -4.0, 8.0, 90, "fence_1"),
             ("fence_long_picket", -4.0, -6.0, 90, "fence_2"), ("mailbox_post", -3.2, 2.0, 0, "mailbox"), ("tree_large", -6.0, 1.0, 0, "tree"),
             ("car_suv", 3.5, 4.0, 0, "car"), ("trash_can_wheelie", -3.0, 0.5, 0, "bin"), ("street_lamp_classic", -2.5, 12.0, 0, "lamp")],
         marks={"sidewalk": [-1.5, 0], "driveway": [-6.0, -1.5], "road": [3.5, 0]}, outdoor=True)
template("highway_shoulder", "Highway shoulder: wide road, jersey barriers, traffic cones, a broken-down car, a truck passing.",
         "highway road motorway freeway breakdown", lambda: _ground(30.0, 60.0), [
             *[("barrier_jersey", -2.0, y, 90, f"barrier_{i}") for i, y in enumerate((-6, -3, 0, 3, 6, 9))], ("car_hatchback", 1.5, 3.0, 0, "broken_car"),
             *[("traffic_cone_std", 1.0 + k * 0.4, -1.0 - k * 0.8, 0, f"cone_{k}") for k in range(4)], ("truck_box", 7.0, 15.0, 0, "truck")],
         marks={"shoulder": [0.5, 0], "car": [1.5, 1.2]}, outdoor=True)
template("harbor", "Harbor dock: wooden pier platform, shipping containers, crates, barrels, rowing boat, lamp posts.",
         "harbor harbour dock port pier boats", lambda: _ground(36.0, 36.0), [
             ("platform_loading_dock", 0, 2.0, 0, "pier"), ("shipping_container_40ft", -8.0, 8.0, 90, "container_1"), ("shipping_container_20ft", -8.0, 11.0, 90, "container_2"),
             ("crate_stack_big", 5.0, 6.0, 0, "crates"), ("barrel_stack_pyramid", 7.0, 2.0, 0, "barrels"), ("boat_rowboat", 2.0, 9.0, 0, "boat"),
             ("street_lamp_classic", -3.0, 4.0, 0, "lamp")],
         marks={"dock": [0, 0], "edge": [0, 4.0]}, outdoor=True)
template("empty_room", "Empty room: four plain walls (front open), a window in the back wall, nothing else. Build on it.",
         "empty room blank space bare", lambda: _room(6.0, 6.0, back=2.8, window=(0,)), [], marks={"center": [0, 0]})
template("empty_hall", "Big empty hall: plain walls, columns, open floor. Good for staging anything.",
         "hall warehouse empty space ballroom gymnasium", lambda: _room(20.0, 20.0, h=6.0, back=10.0), [
             *[("column_square", x, y, 0, f"column_{i}") for i, (x, y) in enumerate([(-6, 2), (6, 2), (-6, 8), (6, 8)])]], marks={"center": [0, 2.0]})

VARIANTS = {
    "": dict(scale=1.0, busy=False, minimal=False, flip=False, desc=""),
    "small": dict(scale=0.8, busy=False, minimal=False, flip=False, desc=" Smaller version."),
    "large": dict(scale=1.3, busy=False, minimal=False, flip=False, desc=" Bigger, more open version."),
    "busy": dict(scale=1.0, busy=True, minimal=False, flip=False, desc=" Busier: extra pieces and clutter."),
    "minimal": dict(scale=1.0, busy=False, minimal=True, flip=False, desc=" Minimal: only the main pieces."),
    "flipped": dict(scale=1.0, busy=False, minimal=False, flip=True, desc=" Mirrored left to right."),
}


def _set_names():
    out = {}
    for tn in T:
        for vn in VARIANTS:
            out[tn + ("_" + vn if vn else "")] = (tn, vn)
    return out


SET_NAMES = _set_names()


def set_has(name):
    return name in SET_NAMES


def set_spec(name):
    """Full placement list for a catalog set: shell pieces and props, with world positions and marks."""
    tn, vn = SET_NAMES[name]
    t, v = T[tn], VARIANTS[vn]
    base = t["base"]()
    k, fx = v["scale"], (-1 if v["flip"] else 1)
    items = list(t["items"]) + (t["busy"] if v["busy"] else [])
    if v["minimal"]:
        items = items[:max(2, (len(items) + 1) // 2)]
    pieces = []
    for nm, sh in base["shell"]:
        sh = dict(sh)
        at = list(sh["at"])
        if nm in ("floor", "ground"):
            sh["size"] = [sh["size"][0] * k, sh["size"][1] * k, sh["size"][2]]
            at[1] *= k
        else:
            at = [at[0] * k * fx, at[1] * k, at[2]]
            if sh.get("size"):
                sh["size"] = [sh["size"][0] * (k if nm == "back_wall" else 1), sh["size"][1] * (k if nm != "back_wall" else 1), sh["size"][2]]
            if "w" in sh:
                sh["w"] = sh["w"] * k
            if "wx" in sh:
                sh["wx"] = sh["wx"] * k * fx
        sh["at"] = at
        pieces.append(dict(sh, name=nm))
    for it in items:
        prop, x, y, rot, nm = it[:5]
        z = it[5] if len(it) > 5 else 0.0
        if not has(prop):
            continue
        r = (-rot if fx < 0 else rot)
        pieces.append(dict(type=prop, at=[x * k * fx, y * k, z], rot=r, name=nm))
    marks = {m: [round(p[0] * k * fx, 2) + 0.0, round(p[1] * k, 2)] for m, p in t["marks"].items()}
    marks.setdefault("center", [0, 0])
    w, d = base["w"] * k, base["d"] * k
    size = f"about {w:.0f} x {d:.0f} m" + (f", back wall at y={base['back'] * k:.1f}" if base["kind"] == "room" else "")
    return dict(name=name, template=tn, desc=t["desc"] + v["desc"], tags=t["tags"] + (" " + vn if vn else ""), size=size,
                marks=marks, pieces=pieces, outdoor=t["outdoor"])


def set_summary(name):
    s = set_spec(name)
    names = [p["name"] for p in s["pieces"] if p["name"] not in ("floor", "ground")]
    return {"name": name, "desc": s["desc"], "size": s["size"], "marks": s["marks"], "objects": names, "outdoor": s["outdoor"]}


def search_sets(q="", limit=12):
    words = _words(q)
    rows = []
    for n, (tn, vn) in SET_NAMES.items():
        t = T[tn]
        sc = (_score(words, tn, t["tags"], "outdoor" if t["outdoor"] else "indoor")
              + 0.25 * _score(words, "", t["desc"].lower(), "")) if words else 0
        if vn:
            sc -= 0.5      # the plain version first
        if words and sc <= 0:
            continue
        rows.append((sc, n))
    rows.sort(key=lambda x: (-x[0], x[1]))
    return [set_summary(n) for _, n in rows[:limit]]


def mentioned(text, max_props=40, max_sets=6):
    """Props and sets a director instruction probably needs (for the AI prompt)."""
    props = search_props(text, limit=max_props) if text else []
    sets = search_sets(text, limit=max_sets) if text else []
    return props, sets
