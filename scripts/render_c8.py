"""Render C8 combos: dense reference | v4_ptsG baseline | best 256 (points field + fill) | best 1024.

Usage: .venv/bin/python scripts/render_c8.py --out-dir docs/media/v5
Writes <out-dir>/c8_<shape>.png; rows = x-y and x-z views; titles carry chamfer and outside fraction.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass, replace
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import tyro  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bench  # noqa: E402

ROOT_DIR = Path(__file__).resolve().parent.parent


@dataclass
class Cfg:
    ckpt256: Path = ROOT_DIR / "runs/v4_ptsG/model.pt"
    ckpt1024: Path = ROOT_DIR / "runs/v5_C5_1024seed2/ckpt_step400/model.pt"
    shapes: tuple[str, ...] = ("torus", "helix", "letterE", "bunny", "twoblobs", "mug")
    out_dir: Path = ROOT_DIR / "docs/media/v5"


def panel(ax, pts, axes: tuple[int, int], title: str) -> None:
    ax.scatter(pts[:, axes[0]], pts[:, axes[1]], s=5, c=pts[:, 3 - sum(axes)], cmap="viridis",
               linewidths=0)
    ax.set(xlim=(-1, 1), ylim=(-1, 1), aspect="equal", xticks=[], yticks=[])
    ax.set_title(title, fontsize=7)


def main() -> None:
    cfg = tyro.cli(Cfg)
    dev = bench.pick_device()
    m256 = bench.load_models(cfg.ckpt256, dev)
    m1024 = bench.load_models(cfg.ckpt1024, dev)
    base = bench.RunOpts()
    best = replace(base, field_mode="points", pc_radius=0.095, pc_width=0.05,
                   fill_attract=1.5, fill_k=128, fill_rho=1.5)
    runs = [
        ("v4_ptsG fitted, 256", m256, base),
        ("best 256: points field + fill", m256, best),
        ("best 1024: seed2@400 fitted, centroid seed", m1024,
         replace(base, max_cells=1024, seed_mode="centroid")),
    ]
    cfg.out_dir.mkdir(parents=True, exist_ok=True)
    for name in cfg.shapes:
        shape = bench.build_test_shape(name)
        cols = [("dense reference", shape.ref[:2048])]
        for label, models, opts in runs:
            r = bench.run_shape(models, shape, 0, opts, return_cells=True)
            cols.append((f"{label}\nchamfer {r['chamfer']:.4f}, outside {r['outside']:.2f}",
                         r["cells"]))
        fig, axs = plt.subplots(2, len(cols), figsize=(2.8 * len(cols), 5.6))
        for j, (title, pts) in enumerate(cols):
            panel(axs[0, j], pts, (0, 1), f"{name}: {title}")
            panel(axs[1, j], pts, (0, 2), "x-z")
        fig.tight_layout()
        fig.savefig(cfg.out_dir / f"c8_{name}.png", dpi=130)
        plt.close(fig)
        print("wrote", name, flush=True)


if __name__ == "__main__":
    main()
