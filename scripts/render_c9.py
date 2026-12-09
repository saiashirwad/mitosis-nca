"""Render C9: reference | v4_ptsG fitted | points+fill eval-only | C9b control | C9b best.

Usage: .venv/bin/python scripts/render_c9.py --ctrl runs/v5_C9b_ctrl/ckpt_step300/model.pt \
    --best runs/v5_C9b_hi/ckpt_step300/model.pt --best-label "C9b hi step300"
Writes docs/media/v5/c9_<shape>.png (x-y and x-z views, titles carry chamfer and outside fraction).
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
    ctrl: Path
    best: Path
    best_label: str = "C9b best"
    base: Path = ROOT_DIR / "runs/v4_ptsG/model.pt"
    shapes: tuple[str, ...] = ("torus", "helix", "letterE", "mug", "bunny", "twoblobs")
    out_dir: Path = ROOT_DIR / "docs/media/v5"


def panel(ax, pts, axes: tuple[int, int], title: str) -> None:
    ax.scatter(pts[:, axes[0]], pts[:, axes[1]], s=5, c=pts[:, 3 - sum(axes)], cmap="viridis",
               linewidths=0)
    ax.set(xlim=(-1, 1), ylim=(-1, 1), aspect="equal", xticks=[], yticks=[])
    ax.set_title(title, fontsize=7)


def main() -> None:
    cfg = tyro.cli(Cfg)
    dev = bench.pick_device()
    fitted = bench.RunOpts()
    pts_fill = replace(fitted, field_mode="points", pc_radius=0.095, pc_width=0.05,
                       fill_attract=1.5, fill_k=128, fill_rho=1.5)
    runs = [
        ("v4_ptsG fitted", bench.load_models(cfg.base, dev), fitted),
        ("v4_ptsG points+fill", bench.load_models(cfg.base, dev), pts_fill),
        ("C9b control (no off-shape loss)", bench.load_models(cfg.ctrl, dev), pts_fill),
        (cfg.best_label, bench.load_models(cfg.best, dev), pts_fill),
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
        fig.savefig(cfg.out_dir / f"c9_{name}.png", dpi=130)
        plt.close(fig)
        print("wrote", name, flush=True)


if __name__ == "__main__":
    main()
