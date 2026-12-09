"""Stage-A continuation: sharpen ShapeEncoder + DNAField occupancy (no NCA rollouts, fast).

Usage: .venv/bin/python scripts/train_field.py --init-from runs/mitosis_3d_v3/model.pt --out runs/field_v4/model.pt
Reports occupancy IoU on fixed validation shapes with encoder DNA and with gradient-optimized DNA
(the upper bound of what browser ES can reach).
"""
from __future__ import annotations

import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import tyro

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR / "scripts"))
from diag_long import load, shapes  # noqa: E402
from train_3d import _shellify, random_rotations  # noqa: E402

from mitosis_nca.model import dna_field_loss  # noqa: E402
from mitosis_nca.shapes3d import sample_procedural_3d_shape  # noqa: E402


@dataclass
class Cfg:
    init_from: Path = ROOT_DIR / "runs/mitosis_3d_v3/model.pt"
    out: Path = ROOT_DIR / "runs/field_v4/model.pt"
    steps: int = 3000
    batch_size: int = 32
    lr: float = 1e-3
    pool_size: int = 2048
    surface_frac: float = 0.3
    eval_every: int = 500
    seed: int = 7


def field_iou(dfd, dna, tgt, grid):
    with torch.no_grad():
        pl = torch.sigmoid(dfd(grid.expand(tgt.shape[0], -1, -1), dna)) > 0.5
        gl = torch.cdist(grid.expand(tgt.shape[0], -1, -1), tgt).min(-1).values < 0.095
    return ((pl & gl).sum(1) / (pl | gl).sum(1)).float().mean().item()


def grad_dna(dfd, dna0, tgt, iters=150):
    dna = dna0.clone().requires_grad_(True)
    opt = torch.optim.Adam([dna], lr=0.05)
    for _ in range(iters):
        loss = dna_field_loss(dfd, dna, tgt)
        opt.zero_grad(); loss.backward(); opt.step()
        with torch.no_grad():
            dna.clamp_(-1, 1)
    return dna.detach()


def main() -> None:
    cfg = tyro.cli(Cfg)
    dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    rng = np.random.default_rng(cfg.seed); torch.manual_seed(cfg.seed)
    enc, dfd, nca = load(cfg.init_from, dev)
    raw = torch.load(cfg.init_from, map_location="cpu", weights_only=False)
    g = torch.linspace(-0.9, 0.9, 24, device=dev)
    grid = torch.stack(torch.meshgrid(g, g, g, indexing="ij"), -1).reshape(1, -1, 3)
    val = torch.from_numpy(np.stack(list(shapes(ROOT_DIR / "assets/shapes", 4).values()))).to(dev)

    def make(n):
        out = []
        for _ in range(n):
            if rng.random() < cfg.surface_frac:
                out.append(_shellify(sample_procedural_3d_shape(1024, rng), 256))
            else:
                out.append(sample_procedural_3d_shape(256, rng))
        return torch.from_numpy(np.stack(out).astype(np.float32)).to(dev)

    print(f"building pool of {cfg.pool_size}...", flush=True)
    pool = make(cfg.pool_size)
    params = list(enc.parameters()) + list(dfd.parameters())
    opt = torch.optim.AdamW(params, lr=cfg.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cfg.steps, eta_min=1e-4)

    def report(step):
        enc.eval(); dfd.eval()
        with torch.no_grad():
            d0 = enc(val)
        i_enc = field_iou(dfd, d0, val, grid)
        i_opt = field_iou(dfd, grad_dna(dfd, d0, val), val, grid)
        enc.train(); dfd.train()
        print(f"  [field] step {step} val IoU enc={i_enc:.3f} gradDNA={i_opt:.3f}", flush=True)

    report(0)
    t0 = time.perf_counter()
    for step in range(1, cfg.steps + 1):
        if step % 100 == 0:
            sl = rng.integers(0, cfg.pool_size - 32)
            pool[sl:sl + 32] = make(32)
        tgt = pool[torch.randint(0, cfg.pool_size, (cfg.batch_size,), device=dev)]
        tgt = torch.einsum("bij,bnj->bni", random_rotations(cfg.batch_size, dev), tgt)
        dna = enc(tgt)
        loss = dna_field_loss(dfd, dna, tgt, n_neg=768)
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(params, 1.0); opt.step(); sched.step()
        if step % 250 == 0:
            print(f"  step {step} bce={loss.item():.4f} {time.perf_counter() - t0:.0f}s", flush=True)
        if step % cfg.eval_every == 0:
            report(step)
    cfg.out.parent.mkdir(parents=True, exist_ok=True)
    raw["encoder"] = {k: v.cpu() for k, v in enc.state_dict().items()}
    raw["dna_field"] = {k: v.cpu() for k, v in dfd.state_dict().items()}
    torch.save(raw, cfg.out)
    print(f"saved {cfg.out}")


if __name__ == "__main__":
    main()
