"""Detailed display model of the JetArm for the GPU viewport (laptop only, SIMULATION ONLY).

Generated with numpy/OpenCV: no downloaded asset, no modelling program. Shapes follow vendor photos
and are approximate; joint frames are the simulator's. Used only by simulation/view3d.py: physics,
contacts, the wrist camera and TinyRenderer keep simulation/model.py + meshes.py.
One mesh per link: the material and its baked ambient occlusion are looked up in one small palette
texture, because PyBullet's OpenGL renderer has one colour per link and no reflections.
"""
import hashlib
import json
import math
import os

import numpy as np

from simulation import model

MATS = [("green", (0.34, 0.80, 0.38)), ("blackmetal", (0.205, 0.208, 0.220)), ("plastic", (0.140, 0.142, 0.152)),
        ("silver", (0.86, 0.87, 0.89)), ("steel", (0.66, 0.65, 0.63)), ("hole", (0.012, 0.012, 0.014)),
        ("pcb", (0.05, 0.075, 0.065)), ("pcbedge", (0.42, 0.50, 0.12)), ("brass", (0.78, 0.58, 0.24)),
        ("rubber", (0.045, 0.045, 0.048)), ("glass", (0.05, 0.07, 0.16)), ("clear", (0.80, 0.84, 0.88)),
        ("port", (0.70, 0.71, 0.73)), ("greendark", (0.22, 0.55, 0.26))]
IDX = {n: i for i, (n, _) in enumerate(MATS)}
SHADES = 64


def palette(path):
    """Columns = materials, rows = baked shade (top = unshaded)."""
    import cv2
    s = np.linspace(1.0, 0.0, SHADES)[:, None, None]
    img = s * np.array([c for _, c in MATS])[None] * 255
    cv2.imwrite(path, cv2.resize(img[:, :, ::-1].astype(np.float32), (len(MATS) * 16, SHADES * 4),
                                 interpolation=cv2.INTER_NEAREST).clip(0, 255).astype(np.uint8))


# ------------------------------------------------------------------ 2D outlines (CCW)
def rect(w, h, cx=0.0, cy=0.0):
    return [(cx - w / 2, cy - h / 2), (cx + w / 2, cy - h / 2), (cx + w / 2, cy + h / 2), (cx - w / 2, cy + h / 2)]


def circle(r, cx=0.0, cy=0.0, n=20):
    return [(cx + r * math.cos(2 * math.pi * i / n), cy + r * math.sin(2 * math.pi * i / n)) for i in range(n)]


def slot(p, q, r, n=6):
    """Stadium around the segment p-q."""
    a = math.atan2(q[1] - p[1], q[0] - p[0])
    return ([(q[0] + r * math.cos(a - math.pi / 2 + math.pi * i / n), q[1] + r * math.sin(a - math.pi / 2 + math.pi * i / n)) for i in range(n + 1)]
            + [(p[0] + r * math.cos(a + math.pi / 2 + math.pi * i / n), p[1] + r * math.sin(a + math.pi / 2 + math.pi * i / n)) for i in range(n + 1)])


def fillet(pts, r, n=3):
    out = []
    for i, p in enumerate(pts):
        a, b = np.subtract(pts[i - 1], p), np.subtract(pts[(i + 1) % len(pts)], p)
        la, lb = np.linalg.norm(a), np.linalg.norm(b)
        a, b = a / la, b / lb
        ang = math.acos(max(-1.0, min(1.0, float(a.dot(b)))))
        if ang > math.pi - 0.05:
            out.append(tuple(p))
            continue
        t = min(r / math.tan(ang / 2), 0.45 * la, 0.45 * lb)
        rr = t * math.tan(ang / 2)
        c = np.add(p, (a + b) / np.linalg.norm(a + b) * rr / math.sin(ang / 2))
        s, e = np.add(p, a * t) - c, np.add(p, b * t) - c
        a0, a1 = math.atan2(s[1], s[0]), math.atan2(e[1], e[0])
        d = (a1 - a0 + math.pi) % (2 * math.pi) - math.pi
        out += [(c[0] + rr * math.cos(a0 + d * k / n), c[1] + rr * math.sin(a0 + d * k / n)) for k in range(n + 1)]
    return out


def area(p):
    return sum(p[i - 1][0] * p[i][1] - p[i][0] * p[i - 1][1] for i in range(len(p))) / 2


def _cross(a, b, c):
    return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])


def _hits(p, q, a, b):
    return _cross(p, q, a) * _cross(p, q, b) < -1e-18 and _cross(a, b, p) * _cross(a, b, q) < -1e-18


def triangulate(outer, holes=()):
    """Ear clipping; holes are joined to the outline by bridges."""
    poly = [tuple(p) for p in outer]
    for h in sorted(holes, key=lambda h: -max(p[0] for p in h)):
        k = max(range(len(h)), key=lambda i: h[i][0])
        edges = [(poly[i - 1], poly[i]) for i in range(len(poly))] + [(g[i - 1], g[i]) for g in holes for i in range(len(g))]
        for j in sorted(range(len(poly)), key=lambda j: math.dist(poly[j], h[k])):
            if not any(_hits(h[k], poly[j], a, b) for a, b in edges):
                break
        poly = poly[:j + 1] + [tuple(p) for p in h[k:] + h[:k + 1]] + poly[j:]
    idx, tris = list(range(len(poly))), []
    while len(idx) > 3:
        best = None
        for k in range(len(idx)):
            i0, i1, i2 = idx[k - 1], idx[k], idx[(k + 1) % len(idx)]
            a, b, c = poly[i0], poly[i1], poly[i2]
            if _cross(a, b, c) <= 1e-14:
                continue
            if any(poly[j] not in (a, b, c) and _cross(a, b, poly[j]) >= 0 and _cross(b, c, poly[j]) >= 0 and _cross(c, a, poly[j]) >= 0
                   for j in idx):
                continue
            q = max(math.dist(a, b), math.dist(b, c), math.dist(a, c)) ** 2 / _cross(a, b, c)
            if best is None or q < best[0]:
                best = (q, k, (a, b, c))
        if best is None:
            break
        tris.append(best[2])
        del idx[best[1]]
    if len(idx) == 3:
        tris.append(tuple(poly[i] for i in idx))
    return tris


def _split(tri, h):
    """Bisect the longest edge until all edges are <= h (flat faces: gives baked shade enough points)."""
    out, todo = [], [tri]
    while todo:
        t = todo.pop()
        d = [math.dist(t[i], t[(i + 1) % 3]) for i in range(3)]
        k = max(range(3), key=lambda i: round(d[i], 9))
        if d[k] <= h:
            out.append(t)
            continue
        a, b, c = t[k], t[(k + 1) % 3], t[(k + 2) % 3]
        m = tuple((x + y) / 2 for x, y in zip(a, b))
        todo += [(a, m, c), (m, b, c)]
    return out


# ------------------------------------------------------------------ mesh
def frame(w):
    w = np.asarray(w, float) / np.linalg.norm(w)
    u = np.cross((0, 0, 1) if abs(w[2]) < 0.9 else (1, 0, 0), w)
    u /= np.linalg.norm(u)
    return u, np.cross(w, u), w


PLANES = {"xy": ((1, 0, 0), (0, 1, 0)), "xz": ((1, 0, 0), (0, 0, 1)), "yz": ((0, 1, 0), (0, 0, 1))}


class Mesh(object):
    def __init__(self):
        self.p, self.n, self.m = [], [], []  # corners (3 per triangle), normals, material per triangle

    def tri(self, p, n, mat):
        p, n = [np.asarray(x, float) for x in p], [np.asarray(x, float) for x in n]
        g = np.cross(p[1] - p[0], p[2] - p[0])
        if g.dot(g) < 1e-22:
            return
        if g.dot(n[0] + n[1] + n[2]) < 0:
            p, n = p[::-1], n[::-1]
        self.p += p
        self.n += n
        self.m.append(IDX[mat])

    def quad(self, a, b, c, d, na, nb, nc, nd, mat):
        self.tri((a, b, c), (na, nb, nc), mat)
        self.tri((a, c, d), (na, nc, nd), mat)

    def prism(self, poly, t, plane="xy", at=(0, 0, 0), mat="green", holes=(), bevel=0.0004, grid=0.008, axes=None):
        """Plate with bevelled edges. Bevel corners take the normals of the faces they join, so one
        flat strip shades like a rounded edge."""
        U, V = (np.asarray(a, float) for a in (axes or PLANES[plane]))
        W, at = np.cross(U, V), np.asarray(at, float)
        P = lambda q, z: at + U * q[0] + V * q[1] + W * z
        N = lambda q: U * q[0] + V * q[1]
        rings = [poly if area(poly) > 0 else poly[::-1]] + [h if area(h) < 0 else h[::-1] for h in holes]
        b, inner = min(bevel, t * 0.45), []
        for ring in rings:
            k = len(ring)
            en = []
            for i in range(k):
                d = np.subtract(ring[(i + 1) % k], ring[i])
                en.append(np.array((d[1], -d[0])) / (np.linalg.norm(d) or 1))
            ins, nrm = [], []
            for i in range(k):
                n1, n2 = en[i - 1], en[i]
                c = max(float(n1.dot(n2)), -0.5)
                ins.append(tuple(np.asarray(ring[i]) - b * (n1 + n2) / (1 + c)))
                if c > 0.75:
                    s = (n1 + n2) / np.linalg.norm(n1 + n2)
                    nrm.append((s, s))
                else:
                    nrm.append((n1, n2))
            inner.append(ins)
            for i in range(k):
                j = (i + 1) % k
                na, nb = N(nrm[i][1]), N(nrm[j][0])
                z = t / 2 - b
                self.quad(P(ring[i], -z), P(ring[j], -z), P(ring[j], z), P(ring[i], z), na, nb, nb, na, mat)
                if b > 0:
                    for s in (1, -1):
                        self.quad(P(ring[i], s * z), P(ring[j], s * z), P(ins[j], s * t / 2), P(ins[i], s * t / 2),
                                  na, nb, W * s, W * s, mat)
        for tr in triangulate(inner[0], inner[1:]):
            for f in _split(tr, grid):
                for s in (1, -1):
                    self.tri([P(q, s * t / 2) for q in f], [W * s] * 3, mat)
        return self

    def box(self, size, at=(0, 0, 0), mat="plastic", bevel=0.0008, r=0.0):
        o = rect(size[0], size[1])
        return self.prism(fillet(o, r) if r else o, size[2], "xy", at, mat, bevel=bevel, grid=0.02)

    def lathe(self, prof, at=(0, 0, 0), axis=(0, 0, 1), mat="silver", n=24, hard=0.8):
        """Revolve (radius, height) points, listed bottom to top along the outside."""
        u, v, w = frame(axis)
        at = np.asarray(at, float)
        seg = []
        for (r0, h0), (r1, h1) in zip(prof, prof[1:]):
            d = math.hypot(r1 - r0, h1 - h0) or 1
            seg.append(((h1 - h0) / d, -(r1 - r0) / d))
        ring = [(math.cos(2 * math.pi * i / n), math.sin(2 * math.pi * i / n)) for i in range(n + 1)]
        for i, ((r0, h0), (r1, h1)) in enumerate(zip(prof, prof[1:])):
            def smooth(j):
                if 0 <= j < len(seg) and seg[i][0] * seg[j][0] + seg[i][1] * seg[j][1] > hard:
                    s = (seg[i][0] + seg[j][0], seg[i][1] + seg[j][1])
                    return s[0] / math.hypot(*s), s[1] / math.hypot(*s)
                return seg[i]
            n0, n1 = smooth(i - 1), smooth(i + 1)
            for (c0, s0), (c1, s1) in zip(ring, ring[1:]):
                d0, d1 = u * c0 + v * s0, u * c1 + v * s1
                self.quad(at + d0 * r0 + w * h0, at + d1 * r0 + w * h0, at + d1 * r1 + w * h1, at + d0 * r1 + w * h1,
                          d0 * n0[0] + w * n0[1], d1 * n0[0] + w * n0[1], d1 * n1[0] + w * n1[1], d0 * n1[0] + w * n1[1], mat)
        return self

    def screw(self, at, axis, r=0.0019, mat="silver", n=12):
        """Pan head with a dark drive recess."""
        h = r * 0.62
        self.lathe([(r, 0), (r, h * 0.45), (r * 0.82, h * 0.85), (r * 0.46, h), (0, h)], at, axis, mat, n, hard=0.55)
        u, v, w = frame(axis)
        for a, b in ((u, v), (v, u)):  # cross recess
            self.prism(rect(r * 0.95, r * 0.24), 0.00008, at=np.asarray(at) + w * (h + 0.00003), axes=(a, np.cross(w, a)),
                       mat="hole", bevel=0)
        return self

    def hole(self, at, axis, r, n=12):
        return self.lathe([(r, 0.00012), (0, 0.00012)], at, axis, "hole", n)

    def merge(self, other):
        self.p += other.p
        self.n += other.n
        self.m += other.m
        return self

    def split(self, *mats):
        """(everything else, triangles of these materials)."""
        ids, parts = [IDX[m] for m in mats], (Mesh(), Mesh())
        for i, m in enumerate(self.m):
            q = parts[m in ids]
            q.p += self.p[3 * i:3 * i + 3]
            q.n += self.n[3 * i:3 * i + 3]
            q.m.append(m)
        return parts

    def write(self, path, shade=None, uv=None):
        p, n = np.round(self.p, 6), np.round(self.n, 3)
        if uv is None:
            u = (np.repeat(self.m, 3) + 0.5) / len(MATS)
            v = np.ones(len(p)) if shade is None else np.clip(shade, 0.02, 0.985)
            uv = np.stack([u, np.minimum(v, 0.985)], 1)
        uv = np.round(uv, 4)
        out = ["# generated display mesh (approximate, from vendor photos)"]
        ids = []
        for key, fmt, a in (("v", "%.6f %.6f %.6f", p), ("vt", "%.4f %.4f", uv), ("vn", "%.3f %.3f %.3f", n)):
            uniq, inv = np.unique(a, axis=0, return_inverse=True)
            out += [key + " " + fmt % tuple(r) for r in uniq]
            ids.append(inv.reshape(-1) + 1)
        f = np.stack(ids, 1).reshape(-1, 9)
        out += ["f %d/%d/%d %d/%d/%d %d/%d/%d" % tuple(r) for r in f]
        with open(path, "w") as fh:
            fh.write("\n".join(out) + "\n")


def bake(mesh, path, ground=None, rays=28, reach=0.045, floor=0.34):
    """Ambient occlusion per vertex by ray casting against the part itself (PyBullet DIRECT)."""
    import pybullet as p
    solid = mesh.split("silver", "hole")[0]
    (solid if solid.m else mesh).write(path)
    c = p.connect(p.DIRECT)
    try:
        p.createMultiBody(0, p.createCollisionShape(p.GEOM_MESH, fileName=path, flags=p.GEOM_FORCE_CONCAVE_TRIMESH,
                                                    physicsClientId=c), physicsClientId=c)
        if ground is not None:
            p.createMultiBody(0, p.createCollisionShape(p.GEOM_BOX, halfExtents=[1, 1, 0.01], physicsClientId=c),
                              basePosition=[0, 0, ground - 0.01], physicsClientId=c)
        pts = np.hstack([np.round(mesh.p, 5), np.round(mesh.n, 2)])
        uniq, inv = np.unique(pts, axis=0, return_inverse=True)
        g = (1 + 5 ** 0.5) / 2
        k = np.arange(rays) + 0.5
        r, a = np.sqrt(k / rays), 2 * np.pi * k / g
        local = np.stack([r * np.cos(a), r * np.sin(a), np.sqrt(1 - r * r)], 1)
        o, nn = uniq[:, :3], uniq[:, 3:] / np.linalg.norm(uniq[:, 3:], axis=1, keepdims=True)
        up = np.where(np.abs(nn[:, 2:3]) < 0.9, [[0, 0, 1.0]], [[1.0, 0, 0]])
        u = np.cross(up, nn)
        u /= np.linalg.norm(u, axis=1, keepdims=True)
        v = np.cross(nn, u)
        d = local[None, :, 0:1] * u[:, None] + local[None, :, 1:2] * v[:, None] + local[None, :, 2:3] * nn[:, None]
        start = o[:, None] + nn[:, None] * 0.00035 + d * 0.0001
        s, e = start.reshape(-1, 3), (start + d * reach).reshape(-1, 3)
        frac = []
        for i in range(0, len(s), 16000):
            frac += [h[2] for h in p.rayTestBatch(s[i:i + 16000].tolist(), e[i:i + 16000].tolist(), numThreads=0, physicsClientId=c)]
        frac = np.asarray(frac).reshape(len(uniq), rays)
    finally:
        p.disconnect(c)
    ao = np.sqrt(np.clip(frac, 0, 1)).mean(axis=1)
    ao = np.where(np.isin(np.repeat(mesh.m, 3), [IDX["silver"]]), 1.0, ao[inv.reshape(-1)])
    q = np.asarray(mesh.p)
    sheen = 0.93 + 0.07 * np.sin(q[:, 2] * 95 + q[:, 0] * 40 + q[:, 1] * 30)  # slow brightness drift of brushed sheet
    mesh.write(path, (floor + (1 - floor) * ao) * sheen)


# ------------------------------------------------------------------ JetArm parts
G = 0.002            # sheet thickness
PALM_Z = 0.028       # finger joints above the gripper link (model.build_urdf)
ARM_W = 0.040        # x size of an arm body
FORK_Y = 0.0242      # centre plane of the outer fork plates
BODY_Y = 0.0208      # centre plane of the inner body plates
# Gripper linkage (display only, approximate): each finger hangs on two parallel links, one geared.
LINK = 0.024         # pivot to pin
SWING = 0.015        # half the finger travel: the links swing evenly to both sides
GEAR, ROD = (0.0125, 0.0165), (0.0258, 0.0248)  # pivots (|y|, z) in the gripper link
GEAR_X = -0.0076     # depth layers, back to front: gears + right plate, right links, left links, left plate
PLATE_X, LINK_X = {-1: -0.0076, 1: -0.0155}, {-1: -0.0103, 1: -0.0129}
LINKAGE = (("r_gear", "r_rod"), ("l_gear", "l_rod"))  # driven by the right / left finger


def link_angle(opening):
    """Angle (rad, + = outwards) that keeps the link pins on a finger opened by this much (m)."""
    return math.asin(max(-1.0, min(1.0, (opening - SWING) / LINK)))


def rosette(m, y, z, s):
    """Servo horn screws on the outer face of a fork plate (photo: centre screw, ring of screws/holes)."""
    ax, y = (0, s, 0), s * y
    m.lathe([(0.0044, 0), (0.0044, 0.0003), (0.0, 0.0003)], (0, y, z), ax, "hole", 18)
    m.screw((0, y + s * 0.0003, z), ax, 0.0027)
    for k in range(8):
        a = math.pi * k / 4 + math.pi / 8
        q = (0.0092 * math.cos(a), y, z + 0.0092 * math.sin(a))
        if k % 2:
            m.screw(q, ax, 0.0018)
        else:
            m.hole(q, ax, 0.0015)


def fork(m, top=0.036):
    """U bracket that turns about the joint at z = 0."""
    r, w = 0.0182, ARM_W / 2
    arc = [(r * math.cos(math.pi + math.pi * i / 14), r * math.sin(math.pi + math.pi * i / 14)) for i in range(15)]
    side = arc + fillet([(r, 0.004), (w, 0.017), (w, top), (-w, top), (-w, 0.017), (-r, 0.004)], 0.0015)
    for s in (1, -1):
        m.prism(side, G, "xz", (0, s * FORK_Y, 0), holes=[circle(0.0036, 0, 0, 16)], bevel=0.0005)
        rosette(m, FORK_Y + G / 2, 0, s)
    m.prism(fillet(rect(ARM_W - 0.002, 2 * FORK_Y - 0.001), 0.002), G, "xy", (0, 0, top - G / 2), holes=[circle(0.006)])
    for x in (w - G / 2, -w + G / 2):  # folded front/back faces
        m.prism(fillet(rect(2 * FORK_Y - G, top - 0.0205, 0, (top + 0.0205) / 2), 0.0012), G, "yz", (x, 0, 0))


def body(m, z0, joint):
    """Hollow plate body from z0 past the next joint, with its servo showing at the open end."""
    w, z1 = ARM_W / 2 - 0.0004, joint + 0.0135
    mid = (z0 + joint - 0.012) / 2
    side = fillet([(-w, z0), (w, z0), (w, z1 - 0.007), (w - 0.007, z1), (-w + 0.007, z1), (-w, z1 - 0.007)], 0.002)
    for s in (1, -1):
        m.prism(side, G, "xz", (0, s * BODY_Y, 0), holes=[slot((0, mid - 0.0065), (0, mid + 0.0085), 0.0031)], bevel=0.0005)
        y = s * (BODY_Y + G / 2)
        for x, z, c in ((-0.0135, z0 + 0.006, "blackmetal"), (0.0135, z0 + 0.006, "silver"), (-0.0135, mid + 0.004, "silver"),
                        (0.0135, mid + 0.004, "blackmetal"), (0.0, z0 + 0.0045, "silver"), (-0.012, joint - 0.0215, "silver"),
                        (0.012, joint - 0.0215, "blackmetal")):
            m.screw((x, y, z), (0, s, 0), 0.0018, c)
    hi = joint - 0.017
    for s in (1, -1):  # front/back covers with the long slot and the arrow mark
        x = s * (w - G / 2)
        tri = [(-0.003, z0 + 0.0065), (0.003, z0 + 0.0065), (0.0, z0 + 0.0105)]
        m.prism(fillet(rect(2 * BODY_Y - G - 0.0012, hi - z0, 0, (hi + z0) / 2), 0.0015), G, "yz", (x, 0, 0),
                holes=[slot((0, z0 + 0.016), (0, hi - 0.006), 0.0012, 4), fillet(tri, 0.0005, 2)])
    servo(m, (0, 0, joint - 0.008), 0.033, 2 * BODY_Y - G - 0.0016, 0.040)
    m.prism(rect(ARM_W - 0.006, 2 * BODY_Y - G - 0.001), 0.001, "xy", (0, 0, z0 + 0.003), "hole", bevel=0)


def servo(m, at, w, d, h, stripe=True):
    """Bus servo: two black shells, green aluminium middle, connector, horn discs on the y axis."""
    x, y, z = at
    s = d * 0.30
    for sgn in (1, -1):
        m.box((w, (d - s) / 2, h), (x, y + sgn * (d + s) / 4, z), "plastic", 0.0009, 0.0015)
    m.box((w + 0.0006, s, h + 0.0006), (x, y, z), "green" if stripe else "plastic", 0.0006, 0.001)
    for sx in (1, -1):
        m.box((0.0010, 0.0046, 0.0085), (x + sx * w / 2, y + d * 0.30, z + h * 0.12), "port", 0.0003)
        m.box((0.0012, 0.0030, 0.0065), (x + sx * w / 2, y + d * 0.30, z + h * 0.12), "hole", 0.0002)


def horns(m, z, y):
    for s in (1, -1):
        m.lathe([(0.0122, 0), (0.0122, 0.0018), (0.0114, 0.0026), (0, 0.0026)], (0, s * y, z), (0, s, 0), "blackmetal", 28)


def base():
    m = Mesh()
    half = [(0.079, 0.040), (0.074, 0.070), (0.063, 0.081), (0.047, 0.077), (0.036, 0.0655), (-0.158, 0.0655),
            (-0.170, 0.079), (-0.188, 0.080), (-0.198, 0.066)]
    outline = fillet([(x, -y) for x, y in half][::-1] + half, 0.006, 4)
    m.prism(outline, 0.0026, "xy", (0, 0, 0.0063), "blackmetal", bevel=0.0006, grid=0.02)
    top = 0.0076
    for x in (0.062, -0.181):
        for y in (0.068, -0.068):  # suction cups with cap nuts
            m.lathe([(0.0175, 0), (0.0168, 0.0009), (0.010, 0.0024), (0.0055, 0.0032), (0.0055, 0.005)], (x, y, 0), mat="clear", n=32)
            m.lathe([(0.0052, 0), (0.0052, 0.0007), (0.0034, 0.0007)], (x, y, top), mat="silver", n=20)
            m.lathe([(0.0034, 0), (0.0034, 0.0026)], (x, y, top + 0.0007), mat="silver", n=6, hard=2)
            m.lathe([(0.0030, 0), (0.0028, 0.0018), (0.0016, 0.0031), (0, 0.0035)], (x, y, top + 0.0033), mat="silver", n=16, hard=0.3)
    # green box: four folded panels with trapezoid notches
    w, z0, z1 = 0.120, top, 0.054
    H = z1 - z0
    a, b, d = 0.029, 0.020, 0.0085
    f = w / 2 - 0.0016
    panel = fillet([(-f, z0), (-a, z0), (-b, z0 + d), (b, z0 + d), (a, z0), (f, z0), (f, z1 - 0.0015), (a, z1 - 0.0015),
                    (b, z1 - d - 0.0015), (-b, z1 - d - 0.0015), (-a, z1 - 0.0015), (-f, z1 - 0.0015)], 0.0014, 2)
    pts = [(u, z0 + H * v, 0.0017) for u in (-0.0505, 0.0505) for v in (0.22, 0.42, 0.58, 0.78)]
    pts += [(u, z0 + H * v, 0.0019) for u in (-0.0085, 0.0085) for v in (0.42, 0.58)]
    for s in (1, -1):
        m.prism(panel, G, "xz", (0, s * (w / 2 - G / 2), 0), bevel=0.0006)
        m.prism(panel, G, "yz", (s * (w / 2 - G / 2), 0, 0), bevel=0.0006)
        for u, z, r in pts:
            m.hole((u, s * w / 2, z), (0, s, 0), r)
            m.hole((s * w / 2, u, z), (s, 0, 0), r)
    m.prism(fillet(rect(w - 0.001, w - 0.001), 0.004), G, "xy", (0, 0, z1 - G / 2), holes=[circle(0.030, n=28)], bevel=0.0006, grid=0.02)
    m.box((0.050, 0.040, 0.036), (0, 0, z0 + 0.020), "plastic")  # base servo seen through the notches
    for x in (0.045, -0.045):
        for y in (0.045, -0.045):
            m.lathe([(0.0028, 0), (0.0028, H - 0.003)], (x, y, z0), mat="brass", n=6, hard=2)
            m.screw((x + 0.007 * np.sign(x), y + 0.007 * np.sign(y), z1), (0, 0, 1), 0.0021)
    # bearing: steel ring between two green plates on standoffs
    m.lathe([(0.0455, 0), (0.0462, 0.0008), (0.0462, 0.0062), (0.0455, 0.007), (0.040, 0.007)], (0, 0, z1), mat="steel", n=56)
    c = 0.054
    octa = fillet([(c * x, c * y) for x, y in ((1, .45), (.45, 1), (-.45, 1), (-1, .45), (-1, -.45), (-.45, -1), (.45, -1), (1, -.45))], 0.012, 5)
    m.prism(octa, G, "xy", (0, 0, z1 + 0.008), holes=[circle(0.0418, n=48)], bevel=0.0006)
    for k in range(8):
        a = math.pi * k / 4 + math.pi / 8
        q = (0.0498 * math.cos(a), 0.0498 * math.sin(a))
        m.lathe([(0.0015, 0), (0.0015, 0.007)], q + (z1,), mat="silver", n=10)
        m.screw(q + (z1 + 0.009,), (0, 0, 1), 0.0021)
    jetson(m, top)
    return m


def jetson(m, z0):
    x0, x1, xc = -0.193, -0.070, -0.1315
    L = x1 - x0
    yb, yt, zb, zt = 0.0560, 0.0440, 0.056, 0.070
    k = 0.011
    win = lambda a0, a1, b0, b1: [(a0 + k, b0), (a1 - k, b0), (a1, b0 + k), (a1, b1 - k), (a1 - k, b1), (a0 + k, b1), (a0, b1 - k), (a0, b0 + k)]
    side = fillet(rect(L, zb - z0, xc, (zb + z0) / 2), 0.002)
    hole = fillet(win(x0 + 0.014, x1 - 0.014, z0 + 0.012, zb - 0.004), 0.002, 2)
    n = np.array([0, zt - zb, yb - yt]) / math.hypot(zt - zb, yb - yt)
    for s in (1, -1):
        m.prism(side, G, "xz", (0, s * (yb - G / 2), 0), "blackmetal", holes=[hole], bevel=0.0006)
        v = np.array([0, s * (yt - yb), zt - zb])
        ln = np.linalg.norm(v)
        m.prism(fillet(rect(L, ln + 0.0006), 0.0012), G, at=np.array([xc, s * (yb + yt) / 2, (zb + zt) / 2]) - np.array([0, s * n[1], n[2]]) * G / 2,
                axes=((1, 0, 0), v / ln), mat="blackmetal", bevel=0.0006)
        for x in (x0 + 0.010, x1 - 0.010):  # feet
            m.box((0.014, 0.012, G), (x, s * (yb - 0.007), z0 + G / 2), "blackmetal", 0.0005)
            m.screw((x, s * (yb - 0.008), z0 + G), (0, 0, 1), 0.0021)
    m.prism(fillet(rect(L, 2 * yt, xc, 0), 0.002), G, "xy", (0, 0, zt - G / 2), "blackmetal",
            holes=[slot((xc, -0.022), (xc, 0.022), 0.0052)], bevel=0.0006, grid=0.02)
    for i in range(9):  # vents
        m.prism(slot((x0 + 0.012 + i * 0.0032, 0.010), (x0 + 0.012 + i * 0.0032, 0.030), 0.0008, 3), 0.0002, "xy", (0, 0, zt + 0.00005), "hole", bevel=0)
    for x in (x0 + 0.008, xc, x1 - 0.008):
        for y in (0.037, -0.037):
            m.screw((x, y, zt), (0, 0, 1), 0.0024)
    # carrier board, module, heatsink with fan, connectors
    zb0 = z0 + 0.010
    for x in (x0 + 0.018, x1 - 0.018):
        for y in (0.036, -0.036):
            m.lathe([(0.0026, 0), (0.0026, 0.0095)], (x, y, z0), mat="brass", n=6, hard=2)
    m.box((0.100, 0.080, 0.0014), (xc, 0, zb0), "pcbedge", 0.0002)
    m.box((0.0994, 0.0794, 0.0014), (xc, 0, zb0 + 0.0002), "pcb", 0.0002)
    m.box((0.070, 0.045, 0.0014), (xc, -0.006, zb0 + 0.007), "pcbedge", 0.0002)
    m.box((0.056, 0.040, 0.004), (xc, -0.006, zb0 + 0.0102), "plastic", 0.0004)
    for i in range(9):
        m.box((0.056, 0.0011, 0.011), (xc, -0.0255 + i * 0.0049, zb0 + 0.0172), "blackmetal", 0.0002)
    fz = zb0 + 0.0227
    m.prism(fillet(rect(0.036, 0.036), 0.003), 0.008, "xy", (xc, -0.006, fz + 0.004), "plastic", holes=[circle(0.0165, n=28)], bevel=0.0006)
    m.lathe([(0.0095, 0), (0.0095, 0.0066), (0.0088, 0.0072), (0, 0.0072)], (xc, -0.006, fz), mat="blackmetal", n=24)
    for i in range(7):
        a = 2 * math.pi * i / 7
        u = np.array([math.cos(a), math.sin(a), 0])
        v = np.cross((0, 0, 1), u) * 0.8 + np.array([0, 0, 0.6])
        m.prism(rect(0.007, 0.009), 0.0006, at=np.array([xc, -0.006, fz + 0.0035]) + u * 0.0126, axes=(u, v / np.linalg.norm(v)), mat="plastic", bevel=0)
    for i in range(3):
        m.box((0.013, 0.0145, 0.0145), (x0 + 0.014, -0.026 + i * 0.019, zb0 + 0.008), "port", 0.0005)
        for dz in (0.0035, -0.0035):
            m.box((0.0004, 0.0118, 0.0042), (x0 + 0.0075, -0.026 + i * 0.019, zb0 + 0.008 + dz), "hole", 0)
    m.box((0.050, 0.005, 0.0085), (xc, 0.0345, zb0 + 0.005), "plastic", 0.0003)
    for i in range(16):
        for dy in (0.0012, -0.0012):
            m.box((0.0007, 0.0007, 0.004), (xc - 0.0235 + i * 0.0031, 0.0345 + dy, zb0 + 0.011), "brass", 0)


def link1(shoulder):
    m = Mesh()
    m.lathe([(0.0405, 0), (0.0412, 0.0005), (0.0412, 0.0018), (0.0405, 0.0025), (0, 0.0025)], (0, 0, -0.0015), mat="green", n=56)
    for k in range(6):
        a = math.pi * k / 3 + 0.3
        m.screw((0.033 * math.cos(a), 0.033 * math.sin(a), 0.001), (0, 0, 1), 0.0021)
    m.prism(fillet(rect(0.036, 0.050), 0.004), G, "xy", (0, 0, 0.002), bevel=0.0005)
    ear = fillet([(-0.017, 0.001), (0.017, 0.001), (0.017, 0.013), (0.012, 0.0168), (-0.012, 0.0168), (-0.017, 0.013)], 0.002)
    for s in (1, -1):
        m.prism(ear, G, "xz", (0, s * FORK_Y, 0), bevel=0.0005)
        for x in (-0.012, 0, 0.012):
            m.screw((x, s * (FORK_Y + G / 2), 0.0055), (0, s, 0), 0.0017)
            m.hole((x * 0.7, s * (FORK_Y + G / 2), 0.0118), (0, s, 0), 0.0014)
    servo(m, (0, 0, 0.0265), 0.034, 0.041, 0.046)
    horns(m, shoulder, 0.0205)
    return m


def arm(length):
    m = Mesh()
    fork(m)
    body(m, 0.0365, length)
    horns(m, length, BODY_Y + G / 2)
    return m


def wrist(length, cam):
    m = Mesh()
    fork(m, 0.032)
    m.box((0.034, 0.040, length - 0.034), (0, 0, (length + 0.030) / 2), "plastic", 0.0009, 0.0015)
    m.box((0.0346, 0.012, length - 0.0335), (0, 0, (length + 0.030) / 2), "green", 0.0005, 0.001)
    m.lathe([(0.0125, 0), (0.0125, 0.0025), (0.0115, 0.0034), (0, 0.0034)], (0, 0, length - 0.0025), mat="blackmetal", n=28)
    # USB camera on a folded black bracket; lens axis = simulated camera axis
    cx, cz = cam[0], cam[2] - 0.0125
    face = fillet([(cx - 0.0175, -0.0195), (cx + 0.0125, -0.0195), (cx + 0.0125, 0.0195), (cx - 0.0175, 0.0195)], 0.003)
    m.prism(face, 0.0018, "xy", (0, 0, cz), "blackmetal", bevel=0.0005)
    cheek = fillet([(cx - 0.0175, cz), (cx - 0.0175, cz - 0.009), (cx + 0.004, cz - 0.032), (cx + 0.0125, cz - 0.032), (cx + 0.0125, cz)], 0.002)
    for s in (1, -1):
        m.prism(cheek, 0.0018, "xz", (0, s * 0.0195, 0), "blackmetal", bevel=0.0005)
        m.screw((cx + 0.0055, s * 0.0204, cz - 0.026), (0, s, 0), 0.0017)
        m.hole((cx - 0.008, s * 0.0204, cz - 0.008), (0, s, 0), 0.0015)
        for x in (cx - 0.0125, cx + 0.0085):
            m.screw((x, s * 0.0145, cz + 0.0009), (0, 0, 1), 0.0017)
    m.prism(fillet(rect(0.026, 0.030, cx - 0.001, 0), 0.0015), 0.0012, "xy", (0, 0, cz - 0.0045), "pcb", bevel=0.0002)
    m.box((0.013, 0.013, 0.004), (cx, 0, cz + 0.0028), "plastic", 0.0005)
    prof = [(0.0068, 0)]
    for i in range(4):  # focus ring ribs
        z = 0.0012 + i * 0.0016
        prof += [(0.0068, z), (0.0074, z + 0.0003), (0.0074, z + 0.0009), (0.0068, z + 0.0012)]
    prof += [(0.0068, 0.0086), (0.0062, 0.0092), (0.0050, 0.0092), (0.0044, 0.0080)]
    m.lathe(prof, (cx, 0, cz + 0.0042), mat="plastic", n=28)
    m.lathe([(0.0045, 0.0080), (0.0030, 0.0086), (0, 0.0089)], (cx, 0, cz + 0.0042), mat="glass", n=20, hard=0.3)
    return m


def gear_outline(cy, cz, phase, rp=0.0125, teeth=18):
    out = []
    for i in range(teeth):
        for f, r in ((0.0, rp - 0.0011), (0.22, rp - 0.0011), (0.36, rp + 0.0010), (0.64, rp + 0.0010), (0.78, rp - 0.0011)):
            a = 2 * math.pi * (i + f + phase) / teeth
            out.append((cy + r * math.cos(a), cz + r * math.sin(a)))
    return out


def gripper():
    """Palm plates with the link pivots on the camera side and the gripper servo behind them."""
    m = Mesh()
    m.lathe([(0.0135, 0), (0.0135, 0.0020), (0.0127, 0.0028), (0, 0.0028)], (0, 0, 0), mat="blackmetal", n=28)
    m.lathe([(0.0098, -0.0085), (0.0098, -0.0012), (0.0135, 0)], mat="plastic", n=28)  # neck to the wrist servo
    m.lathe([(0.0104, -0.0052), (0.0104, -0.0036)], mat="silver", n=28)
    for k in range(4):
        a = math.pi * k / 2 + math.pi / 4
        m.lathe([(0.0014, 0), (0.0014, 0.0004), (0, 0.0006)], (0.0095 * math.cos(a), 0.0095 * math.sin(a), 0.0028), mat="silver", n=10)
    zc = 0.0165
    plate = fillet([(-0.011, 0.0022), (0.011, 0.0022), (0.0235, 0.010), (0.0290, 0.0200), (0.0290, 0.0285), (0.014, 0.0305),
                    (-0.014, 0.0305), (-0.0290, 0.0285), (-0.0290, 0.0200), (-0.0235, 0.010)], 0.004)
    for x in (-0.0050, 0.0062):
        m.prism(plate, 0.0022, "yz", (x, 0, 0), "blackmetal", bevel=0.0005)
    m.box((0.0085, 0.034, 0.018), (0.0006, 0, zc), "plastic", 0.0006)
    for s in (1, -1):  # posts of the outer links
        m.lathe([(0.0015, 0), (0.0015, -0.0061 - LINK_X[s] - 0.0012)], (-0.0061, s * ROD[0], ROD[1]), (-1, 0, 0), "silver", 14)
    # servo, long side along z
    m.box((0.0235, 0.022, 0.034), (0.0245, 0.004, 0.0165), "plastic", 0.0010, 0.0015)
    m.box((0.0060, 0.0226, 0.0346), (0.0255, 0.004, 0.0165), "blackmetal", 0.0005, 0.001)
    for y in (-0.0045, 0.0125):
        for z in (0.0025, 0.0305):
            m.screw((0.0363, y, z), (1, 0, 0), 0.0014)
    m.box((0.0006, 0.013, 0.017), (0.0364, 0.004, 0.0165), "greendark", 0.0002)
    return m


def finger(side):
    """Finger: inner face at 3 mm towards the centre (= the simulator's contact box), 40 mm long."""
    m = Mesh()
    out = fillet([(-0.0026, 0.0405), (-0.0026, 0.0225), (0.0022, 0.0135), (0.0030, 0.0040), (0.0125, 0.0040), (0.0130, 0.0120),
                  (0.0105, 0.0215), (0.0052, 0.0300), (0.0042, 0.0405)], 0.0018)
    y = lambda pts: [(side * a, b) for a, b in pts]
    m.prism(y(out), 0.0125, "yz", (0, 0, 0), "plastic", bevel=0.0010)
    pad = fillet([(-0.0030, 0.0395), (-0.0030, 0.0240), (-0.0018, 0.0240), (-0.0018, 0.0395)], 0.0002, 1)
    m.prism(y(pad), 0.0105, "yz", (0, 0, 0), "rubber", bevel=0.0001)
    knuckle = fillet([(0.0010, 0.0032), (0.0125, 0.0032), (0.0140, 0.0080), (0.0120, 0.0190), (0.0050, 0.0190), (0.0010, 0.0100)], 0.0025)
    m.prism(y(knuckle), 0.0026, "yz", (0.0076, 0, 0), "blackmetal", bevel=0.0005)  # rear plate, above the palm plate
    for a, b in ((0.0045, 0.0065), (0.0088, 0.0145)):
        m.screw((0.0089, side * a, b), (1, 0, 0), 0.0021)
    # front plate with one slot per link pin
    x, pins = PLATE_X[side], [(py - SWING - 0.006, pz - PALM_Z + LINK) for py, pz in (GEAR, ROD)]
    plate = fillet([(-0.0112, 0.0045), (0.0095, 0.0045), (0.0115, 0.0120), (0.0085, 0.0290), (0.0005, 0.0290), (0.0005, 0.0152),
                    (-0.0112, 0.0152)], 0.0020)
    drop = LINK - math.sqrt(LINK ** 2 - SWING ** 2)  # the pin runs on an arc, the finger on a line
    m.prism(y(plate), 0.0022, "yz", (x, 0, 0), "blackmetal", bevel=0.0004,
            holes=[y(slot((a, b - drop), (a, b), 0.00125)) for a, b in pins])
    if x < -0.0100:  # outer layer: spacer to the finger, above the links
        m.box((0.0083, 0.0040, 0.0040), (-0.0104, side * 0.0030, 0.0263), "plastic", 0.0003)
    m.screw((x - 0.0011, side * 0.0040, 0.0263), (-1, 0, 0), 0.0017)
    return m


def link(side, geared):
    """Link upright on its pivot (angle 0), pin at LINK; the driving link is one piece with its gear."""
    m, x = Mesh(), LINK_X[side]
    m.prism(slot((0, 0), (0, LINK), 0.0022), 0.0022, "yz", (x, 0, 0), "blackmetal", bevel=0.0004)
    m.screw((x - 0.0011, 0, 0), (-1, 0, 0), 0.0021)
    if side < 0:  # pin backwards into the slot; flat head, the other side's link passes in front
        m.lathe([(0.0011, 0), (0.0011, 0.0026), (0, 0.0026)], (x + 0.0011, 0, LINK), (1, 0, 0), "silver", 12)
        m.lathe([(0.0014, 0), (0.0014, 0.0002), (0, 0.0002)], (x - 0.0011, 0, LINK), (-1, 0, 0), "silver", 12)
    else:  # pin forwards through the slot
        m.lathe([(0.0011, 0), (0.0011, 0.0028)], (x - 0.0011, 0, LINK), (-1, 0, 0), "silver", 12)
        m.screw((x - 0.0039, 0, LINK), (-1, 0, 0), 0.0019)
    if geared:
        m.prism(gear_outline(0, 0, 0.0 if side > 0 else 0.5), 0.0024, "yz", (GEAR_X, 0, 0), "plastic", bevel=0.0003,
                holes=[circle(0.0034)], grid=0.004)  # open below the hub: no hidden dark corners in the shading
        m.lathe([(0.0035, 0), (0.0035, GEAR_X - x - 0.0023)], (GEAR_X - 0.0012, 0, 0), (-1, 0, 0), "blackmetal", 20)
        for k in range(3):
            a = 2 * math.pi * k / 3 - math.pi / 2
            m.hole((GEAR_X - 0.0012, 0.0078 * math.cos(a), 0.0078 * math.sin(a)), (-1, 0, 0), 0.0013)
    return m


def block(size, bevel=0.0012):
    """Bevelled cube; UV: whole image on the top face, border colour on the other faces."""
    m = Mesh()
    m.prism(fillet(rect(size, size), bevel * 1.2, 2), size, "xy", (0, 0, 0), "plastic", bevel=bevel, grid=1.0)
    p, n = np.asarray(m.p), np.asarray(m.n)
    top = np.repeat((n.reshape(-1, 3, 3)[:, :, 2] > 0.99).all(axis=1), 3)
    uv = np.where(top[:, None], np.stack([0.5 - p[:, 1] / size, 0.5 + p[:, 0] / size], 1), 0.03)
    return m, uv


# ------------------------------------------------------------------ files
def table_texture(path, n=2048, seed=7):
    """Oak planks on the 1 m table (only this view; the wrist camera keeps the simulator's texture)."""
    import cv2
    rng = np.random.RandomState(seed)
    img, edges = np.zeros((n, n, 3), np.float32), np.linspace(0, n, 10).astype(int)
    xs = np.linspace(0, 1, n, dtype=np.float32)[None]
    for a, b in zip(edges, edges[1:]):
        h = b - a
        low = cv2.resize(rng.rand(6, 9).astype(np.float32), (n, h), interpolation=cv2.INTER_CUBIC)
        ys = np.linspace(0, 1, h, dtype=np.float32)[:, None]
        rings = np.sin((ys * rng.uniform(5, 9) + low * 3.2 + xs * rng.uniform(-0.6, 0.6)) * 2 * np.pi)
        fine = cv2.GaussianBlur(rng.rand(h, n).astype(np.float32), (0, 0), sigmaX=7, sigmaY=0.6)
        fine = (fine - fine.mean()) / fine.std()
        pores = cv2.GaussianBlur((rng.rand(h, n) > 0.9985).astype(np.float32), (0, 0), sigmaX=5, sigmaY=0.6)
        v = 1.0 + 0.040 * rings + 0.034 * fine - 0.9 * pores + rng.uniform(-0.05, 0.05)
        tone = np.array([0.42, 0.56, 0.72]) * (1 + rng.uniform(-0.03, 0.03, 3))
        seam = np.minimum(np.arange(h), np.arange(h)[::-1]).astype(np.float32)
        img[a:b] = v[..., None] * tone * (0.45 + 0.55 * np.clip(seam / 2.2, 0, 1))[:, None, None]
    cv2.imwrite(path, np.clip(img * 255, 0, 255).astype(np.uint8))


def _urdf(cfg, parts):
    a, (j, g), palm = cfg["robot"]["approx"], (cfg["robot"]["arm_joints"], cfg["robot"]["gripper_joints"]), PALM_Z
    rows = []
    for name, mesh in parts.items():  # masses are never simulated; they only avoid loader warnings
        rows.append('<link name="%s"><inertial><mass value="0.01"/><inertia ixx="1e-4" ixy="0" ixz="0" iyy="1e-4" iyz="0" izz="1e-4"/>'
                    '</inertial>%s</link>' % (name, "" if mesh is None else
                                             '<visual><geometry><mesh filename="meshes/%s.obj"/></geometry></visual>' % name))

    def joint(name, kind, parent, child, xyz, axis="0 0 1"):
        rows.append('<joint name="%s" type="%s"><parent link="%s"/><child link="%s"/><origin xyz="%g %g %g"/><axis xyz="%s"/>'
                    '<limit lower="-3.2" upper="3.2" effort="5" velocity="2"/></joint>' % ((name, kind, parent, child) + xyz + (axis,)))
    joint(j[0], "revolute", "base_link", "link1", (0, 0, a["base_plate"]["thickness"] + a["base_box"][1] + a["bearing"][1]))
    joint(j[1], "revolute", "link1", "link2", (0, 0, a["shoulder_height"]), "0 1 0")
    joint(j[2], "revolute", "link2", "link3", (0, 0, a["upper_arm"]), "0 1 0")
    joint(j[3], "revolute", "link3", "link4", (0, 0, a["forearm"]), "0 1 0")
    joint(j[4], "revolute", "link4", "link5", (0, 0, a["wrist"]))
    joint("gripper_mount", "fixed", "link5", "gripper_servo_link", (0, 0, 0.008))
    joint(g[0], "prismatic", "gripper_servo_link", "r_finger", (0, -0.006, palm), "0 -1 0")
    joint(g[1], "prismatic", "gripper_servo_link", "l_finger", (0, 0.006, palm), "0 1 0")
    for names, s in zip(LINKAGE, (-1, 1)):
        for name, (y, z) in zip(names, (GEAR, ROD)):
            joint(name + "_joint", "revolute", "gripper_servo_link", name, (0, s * y, z), "%d 0 0" % -s)
    return '<?xml version="1.0"?>\n<robot name="jetarm_display">\n%s\n</robot>\n' % "\n".join(rows)


def build(cfg, out_dir):
    """Directory with jetarm_display.urdf, meshes, palette.png, table.png and block_<size>.obj.
    About 15 s the first time; reused until this file or the robot description changes."""
    robot = {k: cfg["robot"][k] for k in ("approx", "arm_joints", "gripper_joints")}
    offset = cfg["cameras"]["jetarm"]["offset_m"]
    sizes = sorted(set(s["size"] for s in model.object_specs(cfg)[0]))
    with open(os.path.abspath(__file__), "rb") as f:
        key = hashlib.md5(f.read().replace(b"\r\n", b"\n") + json.dumps([robot, offset, sizes], sort_keys=True).encode()).hexdigest()
    out, stamp = os.path.join(out_dir, "display"), os.path.join(out_dir, "display", "stamp.txt")
    if os.path.isfile(stamp):
        with open(stamp) as f:
            if f.read() == key:
                return out
        os.remove(stamp)  # written last: an interrupted build is never reused
    if not os.path.isdir(os.path.join(out, "meshes")):
        os.makedirs(os.path.join(out, "meshes"))
    a = robot["approx"]
    parts = {"base_link": base(), "link1": link1(a["shoulder_height"]), "link2": arm(a["upper_arm"]), "link3": arm(a["forearm"]),
             "link4": wrist(a["wrist"], offset), "link5": None, "gripper_servo_link": gripper(), "r_finger": finger(-1),
             "l_finger": finger(1)}
    for names, s in zip(LINKAGE, (-1, 1)):
        parts.update((name, link(s, name == names[0])) for name in names)
    for name, mesh in parts.items():
        if mesh is not None:
            bake(mesh, os.path.join(out, "meshes", name + ".obj"), 0.0 if name == "base_link" else None)
    with open(os.path.join(out, "jetarm_display.urdf"), "w") as f:
        f.write(_urdf(cfg, parts))
    for size in sizes:
        mesh, uv = block(size)
        mesh.write(os.path.join(out, "block_%g.obj" % size), uv=uv)
    palette(os.path.join(out, "palette.png"))
    table_texture(os.path.join(out, "table.png"))
    with open(stamp, "w") as f:
        f.write(key)
    return out
