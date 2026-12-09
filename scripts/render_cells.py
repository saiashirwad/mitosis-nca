"""Render reference vs grown cells for several cell counts (visual check for C5).

Usage: .venv/bin/python scripts/render_cells.py --n 512 \
    --ckpt runs/v5_C5_512/model.pt --base runs/v4_ptsG/model.pt --out-dir docs/media/v5
Writes <out-dir>/cells_<N>_<shape>.png: columns = dense reference, base checkpoint at its own N,
checkpoint at N (two views each: x-y and x-z); titles carry the absolute bench chamfer.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import tyro  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bench  # noqa: E402

ROOT_DIR = Path(__file__).resolve().parent.parent


@dataclass
class Cfg:
    n: int = 512
    ckpt: Path = ROOT_DIR / "runs/v4_ptsG/model.pt"
    """Checkpoint grown at N cells (zero-shot or fine-tuned)."""
    base: Path = ROOT_DIR / "runs/v4_ptsG/model.pt"
    """Reference checkpoint grown at 256 cells."""
    shapes: tuple[str, ...] = ("bunny", "torus", "helix", "letterE")
    out_dir: Path = ROOT_DIR / "docs/media/v5"
    tag: str = ""
    """Optional label for the N-cell column title (e.g. 'fine-tuned')."""
    seed_mode: str = "origin"
    """Seed position of the N-cell column: 'origin' or 'centroid' (the 256 base stays at origin)."""
    file_tag: str = ""
    """Suffix for the output file name."""


def panel(ax, pts: np.ndarray, axes: tuple[int, int], title: str, size: float) -> None:
    ax.scatter(pts[:, axes[0]], pts[:, axes[1]], s=size, c=pts[:, 2 if axes[1] != 2 else 1],
               cmap="viridis", linewidths=0)
    ax.set_xlim(-1, 1)
    ax.set_ylim(-1, 1)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_title(title, fontsize=7)


def main() -> None:
    cfg = tyro.cli(Cfg)
    dev = bench.pick_device()
    cfg.out_dir.mkdir(parents=True, exist_ok=True)
    base, big = bench.load_models(cfg.base, dev), bench.load_models(cfg.ckpt, dev)
    for name in cfg.shapes:
        shape = bench.build_test_shape(name)
        ref = shape.ref[np.random.default_rng(0).choice(len(shape.ref), 2000, replace=False)]
        cols = [("reference (2000 of 8192)", ref, 3.0)]
        big_label = f"{cfg.tag or cfg.ckpt.parent.name} @{cfg.n}"
        for label, m, n in (("v4_ptsG @256", base, 256), (big_label, big, cfg.n)):
            sm = cfg.seed_mode if m is big else "origin"
            opts = bench.RunOpts(max_cells=n, seed_mode=sm)
            r = bench.run_shape(m, shape, 0, opts, return_cells=True)
            size = 14.0 * 256 / n + 3 if n > 256 else 14.0
            cols.append((f"{label}  chamfer {r['chamfer']:.4f}", r["cells"], size))
        fig, axs = plt.subplots(2, 3, figsize=(7.5, 5.2), dpi=70)
        for j, (title, pts, size) in enumerate(cols):
            panel(axs[0, j], pts, (0, 1), title, size)
            panel(axs[1, j], pts, (0, 2), "", size)
        fig.suptitle(name, fontsize=9)
        fig.tight_layout()
        fig.savefig(cfg.out_dir / f"cells_{cfg.n}{cfg.file_tag}_{name}.png")
        plt.close(fig)
        print("wrote", cfg.out_dir / f"cells_{cfg.n}{cfg.file_tag}_{name}.png", flush=True)


if __name__ == "__main__":
    main()
