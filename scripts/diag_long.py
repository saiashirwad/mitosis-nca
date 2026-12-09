"""Long-horizon diagnostic: does the grown shape hold after step 45 (the browser runs forever)?

Usage: .venv/bin/python scripts/diag_long.py --ckpt runs/mitosis_3d_v3/model.pt --out runs/diag_v3.png
Prints weighted Chamfer at several steps (encoder DNA and ES DNA) and renders target vs grown cells.
"""
from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import tyro

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR / "scripts"))
import copy  # noqa: E402

from train_3d import es_refine_dna_3d  # noqa: E402

from mitosis_nca.model import (  # noqa: E402
    DNAField,
    MitosisNCA,
    PointCloudField,
    ShapeEncoder,
    dna_field_loss,
    weighted_chamfer_loss,
)
from mitosis_nca.shapes3d import sample_heldout_3d_shape, sample_procedural_3d_shape  # noqa: E402

STEPS = [20, 30, 45, 90, 180, 300]


@dataclass
class Cfg:
    ckpt: Path = ROOT_DIR / "runs/mitosis_3d_v3/model.pt"
    out: Path = ROOT_DIR / "runs/diag.png"
    shapes_dir: Path = ROOT_DIR / "assets/shapes"
    n_proc: int = 4
    fit_steps: int = 600
    """Per-mesh genome fine-tune: Adam steps on DNAField weights + DNA (what the browser would run)."""


def load(ckpt: Path, dev):
    raw = torch.load(ckpt, map_location="cpu", weights_only=False)
    m = raw.get("config", {})
    g = lambda k, d: type(d)(m.get(k, d)) if m.get(k) is not None else d  # noqa: E731
    dd = g("dna_dim", 48)
    enc = ShapeEncoder(3, dd); dfd = DNAField(3, dd, hidden=g("dna_hidden", 64))
    nca = MitosisNCA(3, g("channels", 16), dd, g("hidden", 128), sigma_near=g("sigma_near", 0.22),
                     sigma_far=g("sigma_far", 0.52), repel_r=g("repel_r", 0.14), chemotaxis=g("chemotaxis", 0.0))
    enc.load_state_dict(raw["encoder"]); dfd.load_state_dict(raw["dna_field"]); nca.load_state_dict(raw["nca"])
    for x in (enc, dfd, nca):
        x.to(dev).eval()
    return enc, dfd, nca


def fit_genome(dfd, dna0, tgt, steps: int):
    """Browser fine-tune: fit this mesh's DNAField weights + DNA to its occupancy."""
    f = copy.deepcopy(dfd)
    dna = dna0.clone().requires_grad_(True)
    opt = torch.optim.Adam([{"params": f.parameters(), "lr": 3e-3}, {"params": [dna], "lr": 0.02}])
    with torch.enable_grad():
        for _ in range(steps):
            loss = dna_field_loss(f, dna, tgt, n_neg=768)
            opt.zero_grad(); loss.backward(); opt.step()
    return f, dna.detach().clamp(-1, 1)


def shapes(shapes_dir: Path, n_proc: int) -> dict[str, np.ndarray]:
    out = {n: sample_heldout_3d_shape(n, n=256, shapes_dir=shapes_dir, seed=i)
           for i, n in enumerate(["starfish3d", "torus", "bunny", "teapot"])}
    rng = np.random.default_rng(999)
    for i in range(n_proc):
        out[f"proc{i}"] = sample_procedural_3d_shape(256, rng)
    return out


@torch.no_grad()
def curve(nca, dfd, dna, tgt):
    p, h, a, m = nca.init_embryo(1, 256, tgt.device)
    res, snaps, done = {}, {}, 0
    for s in STEPS:
        p, h, a, m, _ = nca.rollout(p, h, a, m, dna, dfd, steps=s - done, max_births=12, fire_rate=1.0)
        done = s
        res[s] = float(weighted_chamfer_loss(p, a, m, tgt)[0])
        snaps[s] = p[0][a[0] > 0.5].cpu().numpy()
    return res, snaps


def main() -> None:
    cfg = tyro.cli(Cfg)
    torch.manual_seed(0)
    dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    enc, dfd, nca = load(cfg.ckpt, dev)
    tg = shapes(cfg.shapes_dir, cfg.n_proc)
    show = [90]
    fig = plt.figure(figsize=(3.0 * (1 + 3 * len(show)), 3.0 * len(tg)), facecolor="#0a0b0f")
    print(f"ckpt={cfg.ckpt}")
    print(f"{'shape':11s} {'dna':4s} " + " ".join(f"s{s:<6d}" for s in STEPS))
    tot = {k: np.zeros(len(STEPS)) for k in ("es", "fit", "pts")}
    for r, (name, t_np) in enumerate(tg.items()):
        tgt = torch.from_numpy(t_np).unsqueeze(0).to(dev)
        with torch.no_grad():
            dna0 = enc(tgt)
        dna_es, _ = es_refine_dna_3d(dfd, dna0, tgt, pop=64, gens=60)
        f_fit, dna_fit = fit_genome(dfd, dna0, tgt, cfg.fit_steps)
        cols = [("target", t_np, "")]
        for lab, dna, fld in [("es", dna_es, dfd), ("fit", dna_fit, f_fit), ("pts", dna0, PointCloudField(tgt))]:
            res, snaps = curve(nca, fld, dna, tgt)
            tot[lab] += np.array([res[s] for s in STEPS])
            print(f"{name:11s} {lab:4s} " + " ".join(f"{res[s]:.4f} " for s in STEPS), flush=True)
            cols += [(f"{lab} s{s}", snaps[s], f"{res[s]:.3f}") for s in show]
        flat = name in ("starfish3d", "torus")
        for c, (title, pts, sub) in enumerate(cols):
            ax = fig.add_subplot(len(tg), len(cols), r * len(cols) + c + 1, projection="3d")
            ax.set_facecolor("#11131a"); ax.set_axis_off()
            for f in (ax.set_xlim, ax.set_ylim, ax.set_zlim):
                f(-0.9, 0.9)
            ax.view_init(elev=68 if flat else 18, azim=25 if flat else -60)
            xyz = (pts[:, 0], pts[:, 1], pts[:, 2]) if flat else (pts[:, 0], pts[:, 2], pts[:, 1])
            if c > 0:
                tt = (t_np[:, 0], t_np[:, 1], t_np[:, 2]) if flat else (t_np[:, 0], t_np[:, 2], t_np[:, 1])
                ax.scatter(*tt, s=4, c="#ffffff", alpha=0.12, depthshade=False)
            ax.scatter(*xyz, s=8, c="#ffffff" if c == 0 else "#facc15", alpha=0.9)
            ax.set_title(f"{name} {title} {sub}", color="#e6edf3", fontsize=8)
    n = len(tg)
    for lab in tot:
        print(f"{'MEAN':11s} {lab:4s} " + " ".join(f"{v / n:.4f} " for v in tot[lab]))
    cfg.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(cfg.out, dpi=70, facecolor=fig.get_facecolor())
    print(f"saved {cfg.out}")


if __name__ == "__main__":
    main()
