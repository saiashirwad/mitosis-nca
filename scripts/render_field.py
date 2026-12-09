"""Render dense reference vs cells grown on the fitted field vs the point-cloud field (C7).

Usage: .venv/bin/python scripts/render_field.py --out-dir docs/media/v5
Writes <out-dir>/c7_<shape>.png: columns = dense reference, fitted DNAField (browser pipeline),
PointCloudField from the 256 input points (one column per width); rows = x-y and x-z views.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass, replace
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
    ckpt: Path = ROOT_DIR / "runs/v4_ptsG/model.pt"
    shapes: tuple[str, ...] = ("torus", "helix", "letterE", "bunny", "twoblobs")
    widths: tuple[float, ...] = (0.05, 0.08)
    radius: float = 0.095
    out_dir: Path = ROOT_DIR / "docs/media/v5"


def panel(ax, pts: np.ndarray, axes: tuple[int, int], title: str) -> None:
    ax.scatter(pts[:, axes[0]], pts[:, axes[1]], s=5, c=pts[:, 3 - sum(axes)], cmap="viridis",
               linewidths=0)
    ax.set(xlim=(-1, 1), ylim=(-1, 1), aspect="equal", xticks=[], yticks=[])
    ax.set_title(title, fontsize=7)


def main() -> None:
    cfg = tyro.cli(Cfg)
    models = bench.load_models(cfg.ckpt, bench.pick_device())
    cfg.out_dir.mkdir(parents=True, exist_ok=True)
    base = bench.RunOpts()
    modes = [("fitted field", base)] + [
        (f"pointcloud r{cfg.radius} w{w}",
         replace(base, field_mode="points", pc_radius=cfg.radius, pc_width=w))
        for w in cfg.widths
    ]
    for name in cfg.shapes:
        shape = bench.build_test_shape(name)
        cols = [("dense reference", shape.ref[:2048], None)]
        for label, opts in modes:
            r = bench.run_shape(models, shape, 0, opts, return_cells=True)
            cols.append((f"{label}\nchamfer {r['chamfer']:.4f}, outside {r['outside']:.2f}",
                         r["cells"], None))
        fig, axs = plt.subplots(2, len(cols), figsize=(2.6 * len(cols), 5.4))
        for j, (title, pts, _) in enumerate(cols):
            panel(axs[0, j], pts, (0, 1), f"{name}: {title}")
            panel(axs[1, j], pts, (0, 2), "x-z")
        fig.tight_layout()
        fig.savefig(cfg.out_dir / f"c7_{name}.png", dpi=130)
        plt.close(fig)
        print("wrote", name, flush=True)


if __name__ == "__main__":
    main()
