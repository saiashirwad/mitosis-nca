from __future__ import annotations

import numpy as np

# Training shapes: broad procedural family so DNA space generalizes continuously.
# Held-out evaluation shapes ("starfish", "heart", "gecko", "teapot") are kept strictly unseen!


def _relax_points(pts: np.ndarray, inside_fn, iters: int = 4, min_dist: float = 0.11) -> np.ndarray:
    """Fast vectorized repulsion so target clouds are evenly spaced without clumps."""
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
        push = (diff * strength[:, :, None]).sum(axis=1) * 0.18
        cand = pts + push
        ok = inside_fn(cand[:, 0], cand[:, 1])
        pts[ok] = cand[ok]
    return pts


def _sample_from_sdf(inside_fn, n: int, rng: np.random.Generator) -> np.ndarray:
    out: list[np.ndarray] = []
    collected = 0
    for _ in range(30):
        batch = rng.uniform(-0.95, 0.95, size=(max(n * 8, 1024), 2)).astype(np.float32)
        mask = inside_fn(batch[:, 0], batch[:, 1])
        hit = batch[mask]
        if hit.shape[0] > 0:
            out.append(hit)
            collected += hit.shape[0]
            if collected >= n:
                break
    if collected < n:
        # Fallback circle if degenerate random params
        ang = rng.uniform(0, 2 * np.pi, size=n)
        rad = np.sqrt(rng.uniform(0, 1, size=n)) * 0.65
        return np.stack([rad * np.cos(ang), rad * np.sin(ang)], axis=1).astype(np.float32)

    pts = np.concatenate(out, axis=0)[:n]
    pts = _relax_points(pts, inside_fn, iters=3)
    pts -= pts.mean(axis=0, keepdims=True)
    scale = float(np.linalg.norm(pts, axis=1).max()) + 1e-6
    return (pts / scale * 0.85).astype(np.float32)


def sample_procedural_train_shape(n: int, rng: np.random.Generator) -> np.ndarray:
    """Sample a random 2D organism silhouette from a rich parametric family."""
    family = int(rng.integers(0, 5))

    if family == 0:
        # Multi-lobed creature (3, 4, 6, 7 arms — skips 5 for held-out starfish)
        lobes = int(rng.choice([3, 4, 6, 7]))
        base_r = float(rng.uniform(0.35, 0.52))
        amp = float(rng.uniform(0.18, 0.36))
        phase = float(rng.uniform(0, 2 * np.pi))
        squash = float(rng.uniform(0.75, 1.25))

        def inside(x: np.ndarray, y: np.ndarray) -> np.ndarray:
            xs = x * squash
            r = np.hypot(xs, y)
            a = np.arctan2(y, xs)
            return r < (base_r + amp * np.cos(lobes * a + phase))

        return _sample_from_sdf(inside, n, rng)

    if family == 1:
        # Branching capsule skeleton (2 to 5 limbs budding from a torso at random angles)
        n_limbs = int(rng.integers(2, 6))
        angles = rng.uniform(0, 2 * np.pi, size=n_limbs)
        lengths = rng.uniform(0.38, 0.78, size=n_limbs)
        widths = rng.uniform(0.10, 0.17, size=n_limbs)
        core_r = float(rng.uniform(0.16, 0.28))

        def inside(x: np.ndarray, y: np.ndarray) -> np.ndarray:
            hit = np.hypot(x, y) < core_r
            for ang, ln, wd in zip(angles, lengths, widths, strict=True):
                ex, ey = np.cos(ang) * ln, np.sin(ang) * ln
                t = np.clip((x * ex + y * ey) / (ln * ln + 1e-6), 0.0, 1.0)
                d = np.hypot(x - t * ex, y - t * ey)
                hit |= d < wd
            return hit

        return _sample_from_sdf(inside, n, rng)

    if family == 2:
        # Curved crescent / C-shape / boomerang
        r_mid = float(rng.uniform(0.45, 0.62))
        thick = float(rng.uniform(0.14, 0.24))
        arc_half = float(rng.uniform(0.9, 2.3))
        rot = float(rng.uniform(0, 2 * np.pi))

        def inside(x: np.ndarray, y: np.ndarray) -> np.ndarray:
            r = np.hypot(x, y)
            a = np.arctan2(y, x) - rot
            a = (a + np.pi) % (2 * np.pi) - np.pi
            return (np.abs(r - r_mid) < thick) & (np.abs(a) < arc_half)

        return _sample_from_sdf(inside, n, rng)

    if family == 3:
        # Dumbbell / twin-lobe / snowman (2 or 3 connected circles)
        n_blobs = int(rng.integers(2, 4))
        cx = rng.uniform(-0.45, 0.45, size=n_blobs)
        cy = rng.uniform(-0.35, 0.35, size=n_blobs)
        rad = rng.uniform(0.22, 0.36, size=n_blobs)

        def inside(x: np.ndarray, y: np.ndarray) -> np.ndarray:
            hit = np.zeros_like(x, dtype=bool)
            for i in range(n_blobs):
                hit |= np.hypot(x - cx[i], y - cy[i]) < rad[i]
                if i > 0:
                    vx, vy = cx[i] - cx[i - 1], cy[i] - cy[i - 1]
                    l2 = vx * vx + vy * vy + 1e-6
                    t = np.clip(((x - cx[i - 1]) * vx + (y - cy[i - 1]) * vy) / l2, 0.0, 1.0)
                    d = np.hypot(x - (cx[i - 1] + t * vx), y - (cy[i - 1] + t * vy))
                    hit |= d < 0.13
            return hit

        return _sample_from_sdf(inside, n, rng)

    # Family 4: Asymmetric T / L / Cross / Arrow bars
    rot = float(rng.uniform(0, 2 * np.pi))
    cr, sr = np.cos(rot), np.sin(rot)
    bar_w = float(rng.uniform(0.14, 0.24))
    bar_h = float(rng.uniform(0.55, 0.80))
    cross_y = float(rng.uniform(-0.35, 0.35))
    cross_w = float(rng.uniform(0.45, 0.75))

    def inside(x: np.ndarray, y: np.ndarray) -> np.ndarray:
        rx = x * cr - y * sr
        ry = x * sr + y * cr
        stem = (np.abs(rx) < bar_w) & (np.abs(ry) < bar_h)
        arm = (np.abs(ry - cross_y) < bar_w) & (np.abs(rx) < cross_w)
        return stem | arm

    return _sample_from_sdf(inside, n, rng)


def sample_heldout_shape(name: str, n: int = 128, seed: int = 0) -> np.ndarray:
    """Strictly held-out recognizable shapes to test unseen DNA generalization + limb regrowth."""
    rng = np.random.default_rng(seed)

    if name == "starfish":

        def inside(x: np.ndarray, y: np.ndarray) -> np.ndarray:
            r = np.hypot(x, y)
            a = np.arctan2(y, x)
            return r < (0.44 + 0.36 * np.cos(5 * a - np.pi / 2))

        return _sample_from_sdf(inside, n, rng)

    if name == "heart":

        def inside(x: np.ndarray, y: np.ndarray) -> np.ndarray:
            sx = x * 1.25
            sy = y * 1.25 - 0.10
            v = sx * sx + sy * sy - 0.62
            return (v * v * v - sx * sx * sy * sy * sy) < 0.0

        return _sample_from_sdf(inside, n, rng)

    if name == "gecko":

        def inside(x: np.ndarray, y: np.ndarray) -> np.ndarray:
            spine = (np.abs(x) < 0.13) & (y > -0.45) & (y < 0.42)
            head = np.hypot(x, y - 0.50) < 0.20
            tail = (np.abs(x - 0.12 * np.sin((y + 0.4) * 5.0)) < 0.09) & (y < -0.36) & (y > -0.78)
            leg1 = (np.abs(y - (0.20 + np.abs(x) * 0.25)) < 0.085) & (np.abs(x) < 0.56)
            leg2 = (np.abs(y - (-0.22 - np.abs(x) * 0.20)) < 0.085) & (np.abs(x) < 0.52)
            return spine | head | tail | leg1 | leg2

        return _sample_from_sdf(inside, n, rng)

    if name == "teapot":

        def inside(x: np.ndarray, y: np.ndarray) -> np.ndarray:
            body = (x * x) / (0.46 * 0.46) + ((y + 0.05) * (y + 0.05)) / (0.36 * 0.36) < 1.0
            lid = np.hypot(x, y - 0.40) < 0.14
            spout = (x < -0.34) & (x > -0.82) & (np.abs(y - (0.04 + (-x - 0.36) * 0.65)) < 0.09)
            hr = np.hypot(x - 0.46, y + 0.02)
            handle = (x > 0.36) & (hr < 0.28) & (hr > 0.13)
            return body | lid | spout | handle

        return _sample_from_sdf(inside, n, rng)

    raise ValueError(f"Unknown heldout shape: {name}")
