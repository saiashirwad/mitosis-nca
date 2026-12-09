"""Broad, fast, on-the-fly 3D training-shape families (numpy only), for exp v5 C3.

Generic, randomised families that cover failure modes of the bench (disconnected parts, thin
plates / shells, curved tubes, boolean combinations, boundary-only targets) WITHOUT containing any
bench shape (see docs/exp_v5_log.md, C3, for the argument). Each family builds a random
point-in-shape predicate `inside(p)` over (N, 3) points; volume targets are uniform
samples of it, surface targets are the points of the shape within a thin band of its boundary.
"""

from __future__ import annotations

import numpy as np

from mitosis_nca.shapes3d import _fps_3d, _relax_3d

BROAD_FAMILIES = ("multi", "slab", "shell", "tube", "csg")
_BOUND = 1.0
_EDGE_BAND = 0.035
"""Surface targets keep inside points that have an outside point within this distance."""


def _rand_rot(rng: np.random.Generator) -> np.ndarray:
    q, r = np.linalg.qr(rng.normal(size=(3, 3)))
    q = q * np.sign(np.diag(r))
    if np.linalg.det(q) < 0:
        q[:, 0] *= -1.0
    return q.astype(np.float32)


def _prim(rng: np.random.Generator, size_lo: float, size_hi: float, kinds=None, center=None):
    """Random convex primitive. Returns (signed_fn, center, radius); fn < 0 is inside."""
    kinds = kinds or ("sphere", "ellipsoid", "box", "cylinder", "capsule")
    kind = kinds[int(rng.integers(0, len(kinds)))]
    s = rng.uniform(size_lo, size_hi, size=3).astype(np.float32)
    c = (rng.uniform(-0.5, 0.5, size=3) if center is None else center).astype(np.float32)
    rot = _rand_rot(rng)
    if kind == "sphere":
        s[:] = s[0]

    def fn(p: np.ndarray) -> np.ndarray:
        q = (p - c) @ rot
        if kind in ("sphere", "ellipsoid"):
            return (np.linalg.norm(q / s, axis=1) - 1.0) * float(s.min())
        if kind == "box":
            d = np.abs(q) - s
            return np.linalg.norm(np.maximum(d, 0.0), axis=1) + np.minimum(d.max(1), 0.0)
        if kind == "cylinder":  # axis = local z, radius s0, half-height s2
            d = np.stack([np.hypot(q[:, 0], q[:, 1]) - s[0], np.abs(q[:, 2]) - s[2]], 1)
            return np.hypot(*np.maximum(d, 0.0).T) + np.minimum(d.max(1), 0.0)
        a = np.array([0.0, 0.0, s[2]], dtype=np.float32)  # capsule: segment on z, radius s0
        t = np.clip(q[:, 2] / max(float(s[2]), 1e-6), -1.0, 1.0)[:, None]
        return np.linalg.norm(q - t * a, axis=1) - s[0]

    return fn, c, float(np.linalg.norm(s))


def _multi(rng: np.random.Generator):
    """2-4 DISCONNECTED primitives separated by random gaps."""
    k = int(rng.integers(2, 5))
    prims: list = []
    for _ in range(k):
        for _try in range(60):
            fn, c, rad = _prim(rng, 0.14, 0.34, ("sphere", "ellipsoid", "box", "capsule"),
                               rng.uniform(-0.75, 0.75, size=3))
            gap = float(rng.uniform(0.08, 0.45))
            if all(np.linalg.norm(c - c2) > 0.8 * (rad + r2) + gap for _, c2, r2 in prims):
                prims.append((fn, c, rad))
                break
    if len(prims) < 2:
        return None
    fns = [f for f, _, _ in prims]
    return lambda p: np.min([f(p) for f in fns], axis=0) < 0


def _slab(rng: np.random.Generator):
    """Thin plate (rectangle or disc), random holes / edge notches, optional bend and pose."""
    a, b = rng.uniform(0.35, 0.8), rng.uniform(0.3, 0.7)
    t = rng.uniform(0.04, 0.10)
    disc = rng.random() < 0.3
    cuts = []
    for _ in range(int(rng.integers(0, 4))):  # holes
        cx, cy = rng.uniform(-0.6 * a, 0.6 * a), rng.uniform(-0.6 * b, 0.6 * b)
        rx, ry = rng.uniform(0.08, 0.25, size=2)
        cuts.append((bool(rng.random() < 0.5), cx, cy, rx, ry))
    for _ in range(int(rng.integers(0, 3))):  # notches carved from an edge
        cx, cy = rng.choice([-a, a]) * rng.uniform(0.8, 1.0), rng.uniform(-b, b)
        cuts.append((False, cx, cy, rng.uniform(0.1, 0.35), rng.uniform(0.08, 0.3)))
    bend = float(rng.uniform(-0.7, 0.7)) if rng.random() < 0.6 else 0.0
    rot = _rand_rot(rng)

    def inside(p: np.ndarray) -> np.ndarray:
        q = p @ rot
        x, y, z = q[:, 0], q[:, 1], q[:, 2] + bend * q[:, 0] ** 2
        ok = (np.hypot(x / a, y / b) < 1.0) if disc else ((np.abs(x) < a) & (np.abs(y) < b))
        ok &= np.abs(z) < t
        for circ, cx, cy, rx, ry in cuts:
            hit = ((x - cx) ** 2 + (y - cy) ** 2 < rx**2) if circ else (
                (np.abs(x - cx) < rx) & (np.abs(y - cy) < ry))
            ok &= ~hit
        return ok

    return inside


def _shell(rng: np.random.Generator):
    """Hollow thin-walled primitive, usually with an opening cut by a random plane."""
    fn, c, rad = _prim(rng, 0.3, 0.6, ("sphere", "ellipsoid", "box", "cylinder"), np.zeros(3))
    wall = float(rng.uniform(0.06, 0.12))
    cut = rng.random() < 0.65
    nrm = rng.normal(size=3).astype(np.float32)
    nrm /= np.linalg.norm(nrm)
    off = float(rng.uniform(0.0, 0.5)) * rad

    def inside(p: np.ndarray) -> np.ndarray:
        f = fn(p)
        ok = (f < 0) & (f > -wall)
        if cut:
            ok &= (p @ nrm) < off
        return ok

    return inside


def _tube(rng: np.random.Generator):
    """Tube of random radius along a random Catmull-Rom spline through 4-6 control points, with
    an optional side branch. NOT a fixed helix / knot: the control points are i.i.d. uniform."""
    def spline(ctrl: np.ndarray, per: int = 22) -> np.ndarray:
        c = np.concatenate([2 * ctrl[:1] - ctrl[1:2], ctrl, 2 * ctrl[-1:] - ctrl[-2:-1]])
        u = np.linspace(0, 1, per, endpoint=False)[:, None]
        segs = []
        for i in range(1, len(c) - 2):
            p0, p1, p2, p3 = c[i - 1], c[i], c[i + 1], c[i + 2]
            segs.append(0.5 * (2 * p1 + (p2 - p0) * u + (2 * p0 - 5 * p1 + 4 * p2 - p3) * u**2
                               + (3 * p1 - p0 - 3 * p2 + p3) * u**3))
        return np.concatenate(segs + [c[-2:-1]])

    ctrl = rng.uniform(-0.7, 0.7, size=(int(rng.integers(4, 7)), 3))
    pts = spline(ctrl)
    if rng.random() < 0.4:  # side branch from a random point on the curve
        s0 = pts[int(rng.integers(len(pts) // 4, 3 * len(pts) // 4))]
        ctrl2 = np.concatenate([s0[None], rng.uniform(-0.7, 0.7, (2, 3))])
        pts = np.concatenate([pts, spline(ctrl2)])
    pts = pts.astype(np.float32)
    r = float(rng.uniform(0.07, 0.15))
    sq = (pts * pts).sum(1)

    def inside(p: np.ndarray) -> np.ndarray:
        d2 = (p * p).sum(1)[:, None] + sq[None] - 2.0 * (p @ pts.T)
        return d2.min(1) < r * r

    return inside


def _csg(rng: np.random.Generator):
    """Union of 2-4 primitives minus 1-2 carved primitives (random boolean combination)."""
    add = [_prim(rng, 0.18, 0.42, center=rng.uniform(-0.4, 0.4, 3))[0]
           for _ in range(int(rng.integers(2, 5)))]
    sub = [_prim(rng, 0.12, 0.3, center=rng.uniform(-0.45, 0.45, 3))[0]
           for _ in range(int(rng.integers(1, 3)))]
    def inside(p: np.ndarray) -> np.ndarray:
        return (np.min([f(p) for f in add], axis=0) < 0) & (np.min([f(p) for f in sub], axis=0) > 0)

    return inside


_BUILDERS = {"multi": _multi, "slab": _slab, "shell": _shell, "tube": _tube, "csg": _csg}


def _draw_inside(inside, rng: np.random.Generator, want: int, max_batches: int = 12):
    """Uniform samples of the shape: coarse draw in the cube, then in the hit bounding box."""
    p = rng.uniform(-_BOUND, _BOUND, size=(20000, 3)).astype(np.float32)
    hit = p[inside(p)]
    if len(hit) < 6:
        return None
    lo, hi = hit.min(0) - 0.04, hit.max(0) + 0.04
    out = [hit]
    n_hit = len(hit)
    for _ in range(max_batches):
        if n_hit >= want:
            break
        q = rng.uniform(lo, hi, size=(20000, 3)).astype(np.float32)
        h = q[inside(q)]
        out.append(h)
        n_hit += len(h)
    pts = np.concatenate(out)
    return pts if len(pts) >= want else None


def _normalise(pts: np.ndarray) -> np.ndarray:
    pts = pts - pts.mean(axis=0, keepdims=True)
    return (pts / (float(np.linalg.norm(pts, axis=1).max()) + 1e-6) * 0.85).astype(np.float32)


def sample_broad_3d_shape(
    n: int, rng: np.random.Generator, surface: bool = False, family: str | None = None
) -> np.ndarray:
    """One random broad-family shape: (n, 3) volume points, or boundary points if surface."""
    fam = family or BROAD_FAMILIES[int(rng.integers(0, len(BROAD_FAMILIES)))]
    for _ in range(20):
        inside = _BUILDERS[fam](rng)
        if inside is None:
            continue
        pts = _draw_inside(inside, rng, 4 * n if surface else n)
        if pts is None:
            continue
        if surface:
            e = _EDGE_BAND
            eye = np.concatenate([np.eye(3), -np.eye(3)]).astype(np.float32) * e
            edge = np.zeros(len(pts), dtype=bool)
            for d in eye:
                edge |= ~inside(pts + d)
            pts = pts[edge]
            if len(pts) < n:
                continue
            return _normalise(_fps_3d(pts, n))
        pts = pts[:n]
        pts = _relax_3d(pts, lambda x, y, z, f=inside: f(np.stack([x, y, z], -1)), iters=2)
        return _normalise(pts)
    raise RuntimeError(f"broad family {fam!r}: no valid shape after 20 tries")
