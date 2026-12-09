"""Cache of browser-style fitted fields (DNAField weights + z) for training the NCA.

The browser fits the DNAField weights and z per mesh (bench.fit_genome: Adam, 600 steps). Here the
same fit is run for K shapes at once with stacked per-shape weights (batched matmuls), then stored
so training can probe a frozen *fitted* field per batch item.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bench  # noqa: E402

from mitosis_nca.model import DNAField, ShapeEncoder, dna_field_loss  # noqa: E402


class BatchedDNAField(nn.Module):
    """K independent copies of a DNAField (3 Linear layers, SiLU) evaluated with bmm.

    params: [W1 (K,in,h), b1 (K,1,h), W2 (K,h,h), b2 (K,1,h), W3 (K,h,1), b3 (K,1,1)].
    forward(coords (K,M,D), dna (K,Z)) -> logits (K,M), same call signature as DNAField.
    """

    def __init__(self, params: list[torch.Tensor], trainable: bool = False) -> None:
        super().__init__()
        self.ps = nn.ParameterList([nn.Parameter(p, requires_grad=trainable) for p in params])

    @staticmethod
    def stack_from(dfd: DNAField, k: int) -> list[torch.Tensor]:
        out = []
        for lin in (dfd.net[0], dfd.net[2], dfd.net[4]):
            w = lin.weight.detach().t().unsqueeze(0).repeat(k, 1, 1).clone()
            b = lin.bias.detach().view(1, 1, -1).repeat(k, 1, 1).clone()
            out += [w, b]
        return out

    def forward(self, coords: torch.Tensor, dna: torch.Tensor) -> torch.Tensor:
        w1, b1, w2, b2, w3, b3 = self.ps
        dna_exp = dna.unsqueeze(1).expand(-1, coords.shape[1], -1)
        x = torch.cat([coords, dna_exp], dim=-1)
        x = torch.nn.functional.silu(torch.baddbmm(b1, x, w1))
        x = torch.nn.functional.silu(torch.baddbmm(b2, x, w2))
        return torch.baddbmm(b3, x, w3).squeeze(-1)


def fit_genomes_batched(
    dfd: DNAField, z0: torch.Tensor, tgt: torch.Tensor, steps: int = 600, chunk: int = 64
) -> tuple[list[torch.Tensor], torch.Tensor]:
    """bench.fit_genome for every item (same Adam lrs, 768 negatives, z clamp), K items at once.

    Returns (stacked params, fitted z (K,Z)). Adam is elementwise so the chunked fit equals K
    independent fits (negatives are drawn per step, shared across the chunk).
    """
    outs: list[list[torch.Tensor]] = []
    zs = []
    for s in range(0, tgt.shape[0], chunk):
        t = tgt[s : s + chunk]
        k = t.shape[0]
        stacked = BatchedDNAField.stack_from(dfd, k)
        f = BatchedDNAField(stacked, trainable=True).to(t.device)
        z = z0[s : s + chunk].detach().clone().requires_grad_(True)
        groups = [{"params": f.parameters(), "lr": 3e-3}, {"params": [z], "lr": 0.02}]
        opt = torch.optim.Adam(groups)
        with torch.enable_grad():
            for _ in range(steps):
                loss = dna_field_loss(f, z, t, n_neg=768) * k  # per-item loss
                opt.zero_grad()
                loss.backward()
                opt.step()
                with torch.no_grad():
                    z.clamp_(-1, 1)
        outs.append([p.detach() for p in f.ps])
        zs.append(z.detach())
    params = [torch.cat([o[i] for o in outs], 0) for i in range(6)]
    return params, torch.cat(zs, 0)


def build_fit_cache(
    path: Path,
    meta: dict,
    enc: ShapeEncoder,
    dfd: DNAField,
    targets: torch.Tensor,
    steps: int = 600,
) -> dict:
    """Load the cache if meta matches, else fit all targets and save. targets: (N,P,3)."""
    if path.exists():
        c = torch.load(path, map_location="cpu", weights_only=False)
        if c["meta"] == meta:
            print(f"[fit-cache] loaded {path} ({c['z'].shape[0]} fields)", flush=True)
            return c
        print(f"[fit-cache] {path} meta mismatch, refitting", flush=True)
    t0 = time.perf_counter()
    dev = targets.device
    with torch.no_grad():
        z0 = enc(targets)
    params, z = fit_genomes_batched(dfd, z0, targets, steps)
    if dev.type == "mps":
        torch.mps.synchronize()
    sec = time.perf_counter() - t0
    c = {
        "meta": meta,
        "targets": targets.cpu(),
        "params": [p.cpu() for p in params],
        "z": z.cpu(),
        "fit_seconds": sec,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(c, path)
    print(f"[fit-cache] fitted {targets.shape[0]} fields in {sec:.1f}s -> {path}", flush=True)
    return c


class MixedField(nn.Module):
    """Items [0:n_fit] read a frozen fitted BatchedDNAField, the rest read `base` (detached)."""

    def __init__(self, fitted: BatchedDNAField | None, base: nn.Module, n_fit: int) -> None:
        super().__init__()
        self.fitted, self.base, self.n_fit = fitted, base, n_fit

    def forward(self, coords: torch.Tensor, dna: torch.Tensor) -> torch.Tensor:
        n = self.n_fit
        if n == 0 or self.fitted is None:
            return self.base(coords, dna)
        with torch.no_grad():  # fixed environment signal, like PointCloudField
            a = self.fitted(coords[:n], dna[:n])
        if n == coords.shape[0]:
            return a
        return torch.cat([a, self.base(coords[n:], dna[n:])], dim=0)


def selftest() -> None:
    """Batched fit must match bench.fit_genome in final loss (same recipe, different RNG)."""
    dev = bench.pick_device()
    m = bench.load_models(Path("runs/v4_ptsG/model.pt"), dev)
    shapes = bench.build_test_set(["starfish3d", "torus", "mug"])
    inp = torch.stack([torch.from_numpy(s.inp) for s in shapes.values()]).to(dev)
    with torch.no_grad():
        z0 = m.enc(inp)
    params, z = fit_genomes_batched(m.dfd, z0, inp, 600)
    bf = BatchedDNAField(params)
    torch.manual_seed(0)
    lb = dna_field_loss(bf, z, inp, n_neg=768).item()
    ls = []
    for i in range(inp.shape[0]):
        f, zi = bench.fit_genome(m.dfd, z0[i : i + 1], inp[i : i + 1], 600)
        ls.append(dna_field_loss(f, zi, inp[i : i + 1], n_neg=768).item())
    seq = float(np.mean(ls))
    print(f"batched loss {lb:.4f} | sequential per-shape mean {seq:.4f} {np.round(ls, 4)}")


if __name__ == "__main__":
    selftest()
