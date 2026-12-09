"""Oracle diagnostics for a 3D checkpoint: is DNA used? does better DNA help? does ES's proxy match rollout?

Usage: .venv/bin/python scripts/diag_oracle.py --ckpt runs/mitosis_3d_v3/model.pt
Conditions per shape: encoder DNA, zero, random, negated, gradient-oracle on DNAField BCE,
gradient-oracle through the actual rollout Chamfer. Prints weighted Chamfer + DNAField BCE.
"""
from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import tyro

sys.path.insert(0, str(Path(__file__).resolve().parent))
from bench import load_models  # noqa: E402

from mitosis_nca.model import dna_field_loss, weighted_chamfer_loss  # noqa: E402
from mitosis_nca.shapes3d import sample_heldout_3d_shape, sample_procedural_3d_shape  # noqa: E402

ROOT_DIR = Path(__file__).resolve().parent.parent


@dataclass
class DiagConfig:
    ckpt: Path = ROOT_DIR / "runs/mitosis_3d_v3/model.pt"
    shapes_dir: Path = ROOT_DIR / "assets/shapes"
    grad_bce_steps: int = 150
    grad_chamfer_steps: int = 25


def main() -> None:
    cfg = tyro.cli(DiagConfig)
    dev = torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
    models = load_models(cfg.ckpt, dev)  # all physics constants (incl. chemotaxis) from the ckpt
    enc, dfd, nca = models.enc, models.dfd, models.nca

    def grow(dna):
        p, h, a, m = nca.init_embryo(1, 256, dev)
        with torch.no_grad():
            p, h, a, m, _ = nca.rollout(p, h, a, m, dna, dfd, steps=90, max_births=12, fire_rate=1.0)
        return p, a, m

    def chamfer(dna, tgt):
        p, a, m = grow(dna)
        with torch.no_grad():
            return float(weighted_chamfer_loss(p, a, m, tgt)[0])

    def bce(dna, tgt):
        torch.manual_seed(0)
        with torch.no_grad():
            return float(dna_field_loss(dfd, dna, tgt))

    rng = np.random.default_rng(123)
    tgts = {n: torch.from_numpy(sample_heldout_3d_shape(n, n=256, shapes_dir=cfg.shapes_dir, seed=0)).unsqueeze(0).to(dev)
            for n in ["starfish3d", "torus", "bunny", "teapot"]}
    for i in range(2):
        tgts[f"proc{i}"] = torch.from_numpy(sample_procedural_3d_shape(256, rng)).unsqueeze(0).to(dev)

    print(f"ckpt={cfg.ckpt} device={dev}")
    for name, tgt in tgts.items():
        with torch.no_grad():
            dna0 = enc(tgt)
        res = {}
        for label, dna in [("enc", dna0), ("zero", torch.zeros_like(dna0)),
                           ("rand", torch.rand_like(dna0) * 2 - 1), ("neg", -dna0)]:
            res[label] = (round(chamfer(dna, tgt), 4), round(bce(dna, tgt), 3))
        sat = float((dna0.abs() > 0.9).float().mean())
        # Gradient-oracle DNA on DNAField BCE (the browser-ES objective, done exactly)
        dna = dna0.clone().requires_grad_(True)
        opt = torch.optim.Adam([dna], lr=0.05)
        for it in range(cfg.grad_bce_steps):
            torch.manual_seed(it)
            loss = dna_field_loss(dfd, dna, tgt)
            opt.zero_grad(); loss.backward(); opt.step()
            with torch.no_grad():
                dna.clamp_(-1, 1)
        res["gradBCE"] = (round(chamfer(dna.detach(), tgt), 4), round(float(loss.detach()), 3))
        # Gradient-oracle DNA through actual rollout Chamfer
        dna = dna0.clone().requires_grad_(True)
        opt = torch.optim.Adam([dna], lr=0.03)
        for it in range(cfg.grad_chamfer_steps):
            p0, h0, a0, m0 = nca.init_embryo(1, 256, dev)
            p1, h1, a1, m1, _ = nca.rollout(p0, h0, a0, m0, dna, dfd, steps=90, max_births=12, fire_rate=1.0)
            loss_c, _ = weighted_chamfer_loss(p1, a1, m1, tgt)
            opt.zero_grad(); loss_c.backward(); opt.step()
            with torch.no_grad():
                dna.clamp_(-1, 1)
        res["gradChamf"] = (round(chamfer(dna.detach(), tgt), 4), "-")
        print(f"{name:11s} sat={sat:.2f} " + "  ".join(f"{k}={v[0]}/{v[1]}" for k, v in res.items()), flush=True)
    print("columns: condition = weightedChamfer / DNAFieldBCE")


if __name__ == "__main__":
    main()
