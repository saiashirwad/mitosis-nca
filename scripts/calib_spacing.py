"""Calibrate adaptive repulsion radius: repel_r = c * mean-NN-distance(256 input points).

c is set so the MEDIAN procedural training-family shape gets repel_r 0.11 (ptsG's value).
Test-shape stats are printed for information only (not used to fit c).
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
import bench  # noqa: E402

from mitosis_nca import shapes3d  # noqa: E402


def mean_nn(pts: np.ndarray) -> float:
    t = torch.from_numpy(np.asarray(pts, dtype=np.float32))
    d = torch.cdist(t, t)
    d.fill_diagonal_(float("inf"))
    return float(d.min(dim=1).values.mean())


def sample(n_shapes: int, seed: int, relax: bool) -> np.ndarray:
    rng = np.random.default_rng(seed)
    if not relax:  # test inputs are iid volume points: skip the training relaxation
        orig = shapes3d._relax_3d
        shapes3d._relax_3d = lambda pts, *a, **k: pts
    try:
        out = []
        for _ in range(n_shapes):
            p = shapes3d.sample_procedural_3d_shape(256, rng)
            out.append(mean_nn(p))
    finally:
        if not relax:
            shapes3d._relax_3d = orig
    return np.array(out)


if __name__ == "__main__":
    for relax in (True, False):
        d = sample(200, 31337, relax)
        q = np.percentile(d, [5, 25, 50, 75, 95])
        print(f"train-family 200 shapes, relaxed={relax}: mean {d.mean():.4f} median {q[2]:.4f} "
              f"pcts5/25/50/75/95 {np.round(q, 4)} -> c(median->0.11) = {0.11 / q[2]:.3f}")
    ts = bench.build_test_set()
    print("bench test inputs (iid / FPS): name, mean NN d, d*c(iid median) ->")
    d_iid = sample(200, 31337, False)
    c = 0.11 / np.median(d_iid)
    for k, s in ts.items():
        d = mean_nn(s.inp)
        print(f"  {k:11s} d_nn {d:.4f}  c*d {c * d:.4f}")
