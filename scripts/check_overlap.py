"""Overlap audit / training-time guard: keep training shapes away from the bench test shapes.

Distance = symmetric chamfer between 256-point clouds after PCA alignment (best of 8 axis sign
flips; training uses random SO(3) rotations so orientation is factored out). Per bench shape the
unit is its own noise floor: the same distance between the shape and a fresh 256-point redraw of it.

  python scripts/check_overlap.py          # nearest training-family shape per bench shape (x floor)

BenchGuard rejects a candidate training shape if it is within ratio x floor of ANY bench shape
(train_3d.py --bench-guard).
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch
import tyro

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bench  # noqa: E402

from mitosis_nca.shapes3d import sample_procedural_3d_shape  # noqa: E402
from mitosis_nca.shapes3d_broad import BROAD_FAMILIES, sample_broad_3d_shape  # noqa: E402

SIGNS = torch.tensor(
    [[sx, sy, sz] for sx in (1, -1) for sy in (1, -1) for sz in (1, -1)], dtype=torch.float32
)


def pca_align(p: np.ndarray) -> np.ndarray:
    p = p - p.mean(0)
    _, vec = np.linalg.eigh(np.cov(p.T))
    return p @ vec[:, ::-1]


def flips(p: np.ndarray) -> torch.Tensor:
    """(n,3) -> (8,n,3) PCA-aligned, all axis sign flips."""
    return torch.from_numpy(pca_align(p).astype(np.float32))[None] * SIGNS[:, None, :]


def best_chamfer(a: torch.Tensor, bs: torch.Tensor) -> torch.Tensor:
    """a (n,3); bs (m,8,n,3) sign-flipped candidates -> (m,) min over flips of symmetric chamfer."""
    m, f, n, _ = bs.shape
    d = torch.cdist(a[None, None].expand(m, f, -1, -1), bs)
    return (d.min(3).values.mean(2) + d.min(2).values.mean(2)).min(1).values / 2


class BenchGuard:
    """Rejects shapes that look like (are within ratio x floor of) any bench test shape."""

    def __init__(self, ratio: float = 1.3, seed: int = 0):
        rng = np.random.default_rng(seed)
        self.ratio = ratio
        self.names: list[str] = []
        self.aligned: list[torch.Tensor] = []
        floors = []
        for name, ts in bench.build_test_set().items():
            a = torch.from_numpy(pca_align(ts.inp).astype(np.float32))
            alt = torch.stack([flips(ts.ref[rng.choice(len(ts.ref), 256, replace=False)])
                               for _ in range(10)])
            floors.append(float(best_chamfer(a, alt).mean()))
            self.names.append(name)
            self.aligned.append(a)
        self.floors = torch.tensor(floors)
        self.n_checked = 0
        self.n_rejected = 0

    def ratios(self, shape: np.ndarray) -> torch.Tensor:
        """(n_bench,) distance of shape to each bench shape, in units of that shape's floor."""
        f = flips(shape)[None]
        d = torch.stack([best_chamfer(a, f)[0] for a in self.aligned])
        return d / self.floors

    def too_close(self, shape: np.ndarray) -> bool:
        self.n_checked += 1
        bad = bool((self.ratios(shape) < self.ratio).any())
        self.n_rejected += bad
        return bad


def main(n_new: int = 1500, n_old: int = 1500, seed: int = 5, ratio: float = 1.15) -> None:
    rng = np.random.default_rng(seed)
    guard = BenchGuard(ratio)
    pools = {"old": [sample_procedural_3d_shape(256, rng) for _ in range(n_old)]}
    for fam in BROAD_FAMILIES:
        pools[fam] = [sample_broad_3d_shape(256, rng, family=fam) for _ in range(n_new // 5)]
    stack = {k: torch.stack([flips(s) for s in v]) for k, v in pools.items()}
    print("min chamfer to the nearest sampled training shape, in units of the bench noise floor")
    print("shape".ljust(11) + "".join(k.rjust(8) for k in stack) + "   floor")
    for i, name in enumerate(guard.names):
        fl = guard.floors[i]
        row = [float(best_chamfer(guard.aligned[i], v).min() / fl) for v in stack.values()]
        print(name.ljust(11) + "".join(f"{r:8.2f}" for r in row) + f"  {float(fl):.4f}")
    print(f"fraction of samples within {guard.ratio}x floor of ANY bench shape (guard rejects):")
    for k, v in pools.items():
        rej = np.mean([bool((guard.ratios(s) < guard.ratio).any()) for s in v])
        print(f"  {k:6s} {rej:.3f}")


if __name__ == "__main__":
    tyro.cli(main)
