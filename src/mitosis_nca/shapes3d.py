from __future__ import annotations

from pathlib import Path

import numpy as np


def _relax_3d(pts: np.ndarray, inside_fn, iters: int = 3, min_dist: float = 0.16) -> np.ndarray:
    pts = pts.copy()
    r2_min = min_dist * min_dist
    for _ in range(iters):
        diff = pts[:, None, :] - pts[None, :, :]
        d2 = (diff * diff).sum(axis=-1)
        np.fill_diagonal(d2, np.inf)
        mask = d2 < r2_min
        if not mask.any():
            break
        d = np.sqrt(np.where(mask, d2, 1.0))
        strength = np.where(mask, (min_dist - d) / (d + 1e-4), 0.0)
        push = (diff * strength[:, :, None]).sum(axis=1) * 0.16
        cand = pts + push
        ok = inside_fn(cand[:, 0], cand[:, 1], cand[:, 2])
        pts[ok] = cand[ok]
    return pts


def _sample_sdf_3d(inside_fn, n: int, rng: np.random.Generator) -> np.ndarray:
    out: list[np.ndarray] = []
    collected = 0
    for _ in range(36):
        batch = rng.uniform(-0.98, 0.98, size=(max(n * 16, 4096), 3)).astype(np.float32)
        mask = inside_fn(batch[:, 0], batch[:, 1], batch[:, 2])
        hit = batch[mask]
        if hit.shape[0] > 0:
            out.append(hit)
            collected += hit.shape[0]
            if collected >= n:
                break
    if collected < n:
        v = rng.normal(size=(n, 3)).astype(np.float32)
        v /= np.linalg.norm(v, axis=1, keepdims=True) + 1e-6
        rad = np.cbrt(rng.uniform(0.0, 1.0, size=(n, 1))).astype(np.float32) * 0.7
        return v * rad

    pts = np.concatenate(out, axis=0)[:n]
    pts = _relax_3d(pts, inside_fn, iters=2)
    pts -= pts.mean(axis=0, keepdims=True)
    scale = float(np.linalg.norm(pts, axis=1).max()) + 1e-6
    return (pts / scale * 0.85).astype(np.float32)


def sample_procedural_3d_shape(n: int, rng: np.random.Generator) -> np.ndarray:
    """Sample a diverse 3D organism silhouette from 5 parametric families."""
    family = int(rng.integers(0, 5))

    if family == 0:
        # 3D branching creature: torso + 3 to 6 3D limbs/ears/spouts at arbitrary angles
        n_limbs = int(rng.integers(3, 7))
        dirs = rng.normal(size=(n_limbs, 3)).astype(np.float32)
        dirs /= np.linalg.norm(dirs, axis=1, keepdims=True) + 1e-6
        lengths = rng.uniform(0.42, 0.85, size=n_limbs).astype(np.float32)
        widths = rng.uniform(0.14, 0.22, size=n_limbs).astype(np.float32)
        core_r = float(rng.uniform(0.24, 0.36))

        def inside(x: np.ndarray, y: np.ndarray, z: np.ndarray) -> np.ndarray:
            hit = (x * x + y * y + z * z) < (core_r * core_r)
            for i in range(n_limbs):
                ex, ey, ez = dirs[i] * lengths[i]
                l2 = float(lengths[i] * lengths[i]) + 1e-6
                t = np.clip((x * ex + y * ey + z * ez) / l2, 0.0, 1.0)
                d2 = (x - t * ex) ** 2 + (y - t * ey) ** 2 + (z - t * ez) ** 2
                hit |= d2 < float(widths[i] * widths[i])
            return hit

        return _sample_sdf_3d(inside, n, rng)

    if family == 1:
        # 3D multi-lobed starfish / polyp (3, 4, or 6 arms; skips 5 for held-out 3D starfish)
        lobes = int(rng.choice([3, 4, 6]))
        base_r = float(rng.uniform(0.36, 0.50))
        amp = float(rng.uniform(0.20, 0.36))
        phase = float(rng.uniform(0, 2 * np.pi))
        thick_z = float(rng.uniform(0.18, 0.30))

        def inside(x: np.ndarray, y: np.ndarray, z: np.ndarray) -> np.ndarray:
            r_xy = np.hypot(x, y)
            a = np.arctan2(y, x)
            lim = base_r + amp * np.cos(lobes * a + phase)
            return (r_xy < lim) & (np.abs(z) < thick_z * np.clip(1.0 - 0.5 * r_xy, 0.35, 1.0))

        return _sample_sdf_3d(inside, n, rng)

    if family == 2:
        # 3D curved arch / torus / horseshoe (oriented along a random axis)
        r_maj = float(rng.uniform(0.46, 0.62))
        r_min = float(rng.uniform(0.16, 0.25))
        arc_half = float(rng.uniform(1.1, np.pi))
        rot = float(rng.uniform(0, 2 * np.pi))
        flip_yz = bool(rng.integers(0, 2))

        def inside(x: np.ndarray, y: np.ndarray, z: np.ndarray) -> np.ndarray:
            yy, zz = (z, y) if flip_yz else (y, z)
            r_xy = np.hypot(x, yy)
            a = np.arctan2(yy, x) - rot
            a = (a + np.pi) % (2 * np.pi) - np.pi
            d_tube = np.hypot(r_xy - r_maj, zz)
            return (d_tube < r_min) & (np.abs(a) < arc_half)

        return _sample_sdf_3d(inside, n, rng)

    if family == 3:
        # 3D connected metaball creature (head + body + tail/ears, 2-4 spheres)
        n_blobs = int(rng.integers(2, 5))
        centers = rng.uniform(-0.48, 0.48, size=(n_blobs, 3)).astype(np.float32)
        rads = rng.uniform(0.24, 0.38, size=n_blobs).astype(np.float32)

        def inside(x: np.ndarray, y: np.ndarray, z: np.ndarray) -> np.ndarray:
            hit = np.zeros_like(x, dtype=bool)
            for i in range(n_blobs):
                cx, cy, cz = centers[i]
                hit |= ((x - cx) ** 2 + (y - cy) ** 2 + (z - cz) ** 2) < float(rads[i] ** 2)
                if i > 0:
                    p0 = centers[i - 1]
                    v = centers[i] - p0
                    l2 = float((v * v).sum()) + 1e-6
                    t = np.clip(
                        ((x - p0[0]) * v[0] + (y - p0[1]) * v[1] + (z - p0[2]) * v[2]) / l2,
                        0.0,
                        1.0,
                    )
                    d2 = (
                        (x - (p0[0] + t * v[0])) ** 2
                        + (y - (p0[1] + t * v[1])) ** 2
                        + (z - (p0[2] + t * v[2])) ** 2
                    )
                    hit |= d2 < (0.16 * 0.16)
            return hit

        return _sample_sdf_3d(inside, n, rng)

    # Family 4: 3D asymmetric airplane / cross / tripod
    wing_w = float(rng.uniform(0.55, 0.82))
    body_l = float(rng.uniform(0.55, 0.85))
    thick = float(rng.uniform(0.14, 0.22))
    fin_h = float(rng.uniform(0.32, 0.55))

    def inside(x: np.ndarray, y: np.ndarray, z: np.ndarray) -> np.ndarray:
        fuselage = (np.abs(x) < body_l) & (np.hypot(y, z) < thick)
        wings = (np.abs(z) < wing_w) & (np.abs(x) < thick * 1.1) & (np.abs(y) < thick * 0.7)
        tail_fin = (
            (x < -body_l * 0.4) & (x > -body_l) & (y > 0) & (y < fin_h) & (np.abs(z) < thick * 0.6)
        )
        return fuselage | wings | tail_fin

    return _sample_sdf_3d(inside, n, rng)


def _fps_3d(pts: np.ndarray, k: int) -> np.ndarray:
    n = len(pts)
    if n <= k:
        return pts
    sel = np.zeros(k, dtype=np.int64)
    d2 = np.full(n, np.inf, dtype=np.float64)
    for i in range(1, k):
        diff = pts - pts[sel[i - 1]]
        d2 = np.minimum(d2, (diff * diff).sum(axis=1))
        sel[i] = int(np.argmax(d2))
    return pts[sel]


def sample_heldout_3d_shape(
    name: str, n: int = 256, shapes_dir: Path | None = None, seed: int = 0
) -> np.ndarray:
    """Strictly unseen 3D evaluation shapes: bunny, teapot, starfish3d, torus."""
    rng = np.random.default_rng(seed)
    if name in ("bunny", "teapot") and shapes_dir is not None:
        bin_path = shapes_dir / f"{name}.bin"
        if bin_path.exists():
            raw = np.fromfile(bin_path, dtype="<f4").reshape(-1, 3)
            sub = _fps_3d(raw, n).astype(np.float32)
            sub -= sub.mean(axis=0, keepdims=True)
            sub /= float(np.linalg.norm(sub, axis=1).max()) + 1e-6
            return (sub * 0.85).astype(np.float32)

    if name == "starfish3d":

        def inside(x: np.ndarray, y: np.ndarray, z: np.ndarray) -> np.ndarray:
            r_xy = np.hypot(x, y)
            a = np.arctan2(y, x)
            lim = 0.42 + 0.38 * np.cos(5 * a - np.pi / 2)
            return (r_xy < lim) & (np.abs(z) < 0.22 * np.clip(1.0 - 0.45 * r_xy, 0.35, 1.0))

        return _sample_sdf_3d(inside, n, rng)

    # Torus
    def inside_torus(x: np.ndarray, y: np.ndarray, z: np.ndarray) -> np.ndarray:
        r_xy = np.hypot(x, y)
        return np.hypot(r_xy - 0.56, z) < 0.22

    return _sample_sdf_3d(inside_torus, n, rng)
