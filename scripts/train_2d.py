from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import trackio
import tyro

from mitosis_nca.model import (
    DNAField,
    MitosisNCA,
    ShapeEncoder,
    amputate_batch,
    dna_field_loss,
    weighted_chamfer_loss,
)
from mitosis_nca.shapes import sample_heldout_shape, sample_procedural_train_shape

ROOT_DIR = Path(__file__).resolve().parent.parent


@dataclass
class Train2DConfig:
    """Train universal DNA-conditioned 2D True Mitosis NCA + PointNet encoder."""

    run_name: str = "mitosis_2d_v5_dna_sdf"
    """Run name logged to Trackio and runs/."""
    steps: int = 700
    """Total gradient update steps (~5 min on M5)."""
    batch_size: int = 16
    """Organisms per batch."""
    max_cells: int = 128
    """Cell slot pool size (1 seed -> up to max_cells)."""
    dna_dim: int = 32
    """DNA vector size optimized live in browser."""
    channels: int = 16
    """Per-cell chemical state channels."""
    hidden: int = 128
    """MitosisNCA MLP hidden width."""
    t_grow: int = 28
    """Phase 1 growth rollout steps from 1 seed cell."""
    t_regrow: int = 24
    """Phase 2 regrowth rollout steps after limb amputation."""
    lr: float = 8e-4
    """Initial AdamW learning rate."""
    pool_size: int = 512
    """Pre-generated procedural training shape pool (refreshed dynamically)."""
    es_pop: int = 64
    """Parallel embryo population size for forward-only ES DNA refinement eval."""
    es_gens: int = 35
    """Generations of forward-only ES DNA refinement on unseen test shapes."""
    seed: int = 42
    """Random seed."""
    device: str = "auto"
    """Device: auto, cuda, mps, or cpu."""


def build_shape_pool(pool_size: int, n_pts: int, rng: np.random.Generator) -> torch.Tensor:
    shapes = [sample_procedural_train_shape(n_pts, rng) for _ in range(pool_size)]
    return torch.from_numpy(np.stack(shapes, axis=0))  # (P, N, 2)


def pick_device(requested: str, encoder: ShapeEncoder, nca: MitosisNCA) -> torch.device:
    if requested != "auto":
        return torch.device(requested)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if not torch.backends.mps.is_available():
        return torch.device("cpu")

    # Quick 3-step benchmark: CPU vs MPS
    rng = np.random.default_rng(0)
    sample = build_shape_pool(8, 128, rng)
    times: dict[str, float] = {}
    for name in ("cpu", "mps"):
        dev = torch.device(name)
        enc_t = ShapeEncoder(dim=2, dna_dim=encoder.dna_dim).to(dev)
        df_t = DNAField(dim=2, dna_dim=encoder.dna_dim).to(dev)
        nca_t = MitosisNCA(dim=2, channels=nca.channels, dna_dim=nca.dna_dim, hidden=96).to(dev)
        opt = torch.optim.AdamW(
            list(enc_t.parameters()) + list(df_t.parameters()) + list(nca_t.parameters()), lr=1e-3
        )
        tgt = sample.to(dev)
        try:
            for it in range(4):
                if it == 1:
                    if name == "mps":
                        torch.mps.synchronize()
                    t0 = time.perf_counter()
                dna = enc_t(tgt)
                pos, h, alive, mass = nca_t.init_embryo(8, 128, dev)
                pos, h, alive, mass, _ = nca_t.rollout(pos, h, alive, mass, dna, df_t, steps=16)
                ch, cnt = weighted_chamfer_loss(pos, alive, mass, tgt)
                loss = ch + 0.1 * cnt
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
            if name == "mps":
                torch.mps.synchronize()
            times[name] = (time.perf_counter() - t0) / 3.0  # type: ignore[possibly-undefined]
            print(f"  bench [{name}]: {times[name] * 1000:.1f} ms/step", flush=True)
        except Exception as exc:
            print(f"  bench [{name}] failed: {exc}", flush=True)
            times[name] = float("inf")
    chosen = "mps" if times.get("mps", float("inf")) < times.get("cpu", float("inf")) else "cpu"
    return torch.device(chosen)


@torch.no_grad()
def es_refine_dna(
    dna_field: DNAField,
    dna_init: torch.Tensor,
    target: torch.Tensor,
    pop: int,
    gens: int,
    sigma: float = 0.28,
    lr: float = 0.35,
) -> tuple[torch.Tensor, float]:
    """Forward-only ES optimizing ONLY the 32-float DNA against target occupancy (~50ms!)."""
    device = dna_init.device
    dna = dna_init.clone()

    n_pos = target.shape[1]
    rand_pts = torch.empty((1, 256, target.shape[2]), device=device).uniform_(-1.05, 1.05)
    diff = rand_pts.unsqueeze(2) - target.unsqueeze(1)
    min_d = torch.sqrt((diff * diff).sum(dim=-1).min(dim=2).values + 1e-6)
    rand_labels = (min_d < 0.085).to(target.dtype)
    q_pts = torch.cat([target, rand_pts], dim=1).expand(pop, -1, -1)
    q_lbl = torch.cat([torch.ones((1, n_pos), device=device), rand_labels], dim=1).expand(pop, -1)

    best_dna = dna.clone()
    best_loss = float("inf")

    for g in range(gens):
        cur_sigma = sigma * (0.35 + 0.65 * (1.0 - g / max(1, gens)))
        half = pop // 2
        eps_half = torch.randn((half, dna.shape[1]), device=device)
        eps = torch.cat([eps_half, -eps_half], dim=0)
        cand_dna = torch.clamp(dna + cur_sigma * eps, -1.0, 1.0)

        logits = dna_field(q_pts, cand_dna)
        losses = torch.nn.functional.binary_cross_entropy_with_logits(
            logits, q_lbl, reduction="none"
        ).mean(dim=1)

        min_idx = int(torch.argmin(losses).item())
        if float(losses[min_idx].item()) < best_loss:
            best_loss = float(losses[min_idx].item())
            best_dna = cand_dna[min_idx : min_idx + 1].clone()

        fitness = -losses
        adv = (fitness - fitness.mean()) / fitness.std().clamp(min=1e-5)
        grad = (adv.unsqueeze(1) * eps).mean(dim=0, keepdim=True) / cur_sigma
        dna = torch.clamp(dna + lr * cur_sigma * grad, -1.0, 1.0)

    return best_dna, best_loss


@torch.no_grad()
def evaluate_unseen(
    encoder: ShapeEncoder,
    dna_field: DNAField,
    nca: MitosisNCA,
    cfg: Train2DConfig,
    device: torch.device,
    out_png: Path,
) -> dict[str, dict[str, float]]:
    encoder.eval()
    dna_field.eval()
    nca.eval()
    names = ["starfish", "heart", "gecko", "teapot"]

    fig, axes = plt.subplots(4, 4, figsize=(13.5, 13.0), facecolor="#0a0b0f")
    plt.subplots_adjust(left=0.04, right=0.98, top=0.93, bottom=0.02, wspace=0.08, hspace=0.16)
    col_titles = [
        "1. Zero-Shot DNA (1→N)",
        "2. After 60-Gen ES DNA",
        "3. Limb Amputated",
        "4. Regrown via Mitosis",
    ]
    report: dict[str, dict[str, float]] = {}

    for row, name in enumerate(names):
        tgt_np = sample_heldout_shape(name, n=cfg.max_cells, seed=row + 10)
        tgt = torch.from_numpy(tgt_np).unsqueeze(0).to(device)
        dna0 = encoder(tgt)

        p0, h0, a0, m0 = nca.init_embryo(1, cfg.max_cells, device)
        p1, h1, a1, m1, _ = nca.rollout(
            p0, h0, a0, m0, dna0, dna_field, steps=cfg.t_grow, fire_rate=1.0
        )
        ch_zero, _ = weighted_chamfer_loss(p1, a1, m1, tgt)

        dna_es, _ = es_refine_dna(dna_field, dna0, tgt, pop=cfg.es_pop, gens=60)
        pe0, he0, ae0, me0 = nca.init_embryo(1, cfg.max_cells, device)
        pe1, he1, ae1, me1, _ = nca.rollout(
            pe0, he0, ae0, me0, dna_es, dna_field, steps=cfg.t_grow, fire_rate=1.0
        )
        ch_es, _ = weighted_chamfer_loss(pe1, ae1, me1, tgt)

        live_mask = ae1[0] > 0.5
        live_idx = torch.nonzero(live_mask, as_tuple=False).squeeze(-1)
        x_thresh = torch.quantile(pe1[0, live_idx, 0], 0.65)
        chopped = live_idx[pe1[0, live_idx, 0] > x_thresh]
        pc, hc, ac, mc = pe1.clone(), he1.clone(), ae1.clone(), me1.clone()
        ac[0, chopped] = 0.0
        mc[0, chopped] = 0.0
        hc[0, chopped] = 0.0
        pc[0, chopped] = 0.0
        n_after_chop = int(ac.sum().item())

        pr, hr, ar, mr, regrow_births = nca.rollout(
            pc, hc, ac, mc, dna_es, dna_field, steps=cfg.t_regrow, fire_rate=1.0
        )
        ch_regrow, _ = weighted_chamfer_loss(pr, ar, mr, tgt)

        report[name] = {
            "chamfer_zeroshot": round(float(ch_zero.item()), 4),
            "chamfer_es": round(float(ch_es.item()), 4),
            "chamfer_regrown": round(float(ch_regrow.item()), 4),
            "cells_grown": int(ae1.sum().item()),
            "cells_after_chop": n_after_chop,
            "cells_regrown": int(ar.sum().item()),
            "regrow_births": int(regrow_births),
        }

        panels = [
            (
                p1[0].cpu().numpy(),
                a1[0].cpu().numpy(),
                f"ch={ch_zero.item():.3f} | n={int(a1.sum())}",
            ),
            (
                pe1[0].cpu().numpy(),
                ae1[0].cpu().numpy(),
                f"ch={ch_es.item():.3f} | n={int(ae1.sum())}",
            ),
            (
                pc[0].cpu().numpy(),
                ac[0].cpu().numpy(),
                f"cut -> {n_after_chop} cells",
            ),
            (
                pr[0].cpu().numpy(),
                ar[0].cpu().numpy(),
                f"ch={ch_regrow.item():.3f} | +{regrow_births} born",
            ),
        ]

        for col, (pts_c, alive_c, sub) in enumerate(panels):
            ax = axes[row, col]
            ax.set_facecolor("#11131a")
            ax.set_xlim(-1.05, 1.05)
            ax.set_ylim(-1.05, 1.05)
            ax.set_aspect("equal")
            ax.set_xticks([])
            ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_color("#262b38")
            # Ghost target silhouette
            ax.scatter(tgt_np[:, 0], tgt_np[:, 1], s=14, c="#ffffff", alpha=0.14, edgecolors="none")
            live = pts_c[alive_c > 0.5]
            color = "#22d3ee" if col == 3 else "#facc15"
            ax.scatter(live[:, 0], live[:, 1], s=22, c=color, alpha=0.92, edgecolors="none")
            if col == 2:
                ax.axvline(float(x_thresh.item()), color="#f87171", linestyle="--", linewidth=1.6)
            title = f"{col_titles[col]}\n{sub}" if row == 0 else sub
            ax.set_title(title, color="#e6edf3", fontsize=9.5, pad=4)
            if col == 0:
                ax.set_ylabel(name.upper(), color="#f0f6fc", fontsize=10, fontweight="bold")

    fig.suptitle(
        "DNA-Conditioned True Mitosis NCA — 4 Strictly Unseen Shapes "
        "(1 Seed -> Grow -> Chop -> Regrow)",
        color="#f0f6fc",
        fontsize=12,
        fontweight="bold",
        y=0.975,
    )
    fig.savefig(out_png, dpi=150, facecolor=fig.get_facecolor())
    plt.close(fig)
    return report


def main() -> None:
    cfg = tyro.cli(Train2DConfig)
    rng = np.random.default_rng(cfg.seed)
    torch.manual_seed(cfg.seed)

    encoder = ShapeEncoder(dim=2, dna_dim=cfg.dna_dim)
    dna_field = DNAField(dim=2, dna_dim=cfg.dna_dim, hidden=64)
    nca = MitosisNCA(dim=2, channels=cfg.channels, dna_dim=cfg.dna_dim, hidden=cfg.hidden)
    device = pick_device(cfg.device, encoder, nca)
    encoder.to(device)
    dna_field.to(device)
    nca.to(device)

    n_enc = sum(p.numel() for p in encoder.parameters())
    n_df = sum(p.numel() for p in dna_field.parameters())
    n_nca = sum(p.numel() for p in nca.parameters())
    print(
        f"Training on {device} | enc={n_enc:,} | dna_field={n_df:,} | nca={n_nca:,} "
        f"| steps={cfg.steps}",
        flush=True,
    )

    run_dir = ROOT_DIR / "runs" / cfg.run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    trackio.init(project="mitosis-nca", name=cfg.run_name, config=asdict(cfg))

    pool = build_shape_pool(cfg.pool_size, cfg.max_cells, rng).to(device)
    params = list(encoder.parameters()) + list(dna_field.parameters()) + list(nca.parameters())
    optimizer = torch.optim.AdamW(params, lr=cfg.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg.steps, eta_min=1e-4)

    t0 = time.perf_counter()
    best_ch = float("inf")
    best_state: dict[str, dict] | None = None

    for step in range(1, cfg.steps + 1):
        if step % 200 == 0:
            fresh = build_shape_pool(64, cfg.max_cells, rng).to(device)
            slot = (step // 200 * 64) % cfg.pool_size
            pool[slot : slot + 64] = fresh[: min(64, cfg.pool_size - slot)]

        idx = torch.randint(0, cfg.pool_size, (cfg.batch_size,), device=device)
        target = pool[idx]

        dna = torch.clamp(
            encoder(target) + 0.02 * torch.randn((cfg.batch_size, cfg.dna_dim), device=device),
            -1.0,
            1.0,
        )
        l_dna = dna_field_loss(dna_field, dna, target)

        pos, h, alive, mass = nca.init_embryo(cfg.batch_size, cfg.max_cells, device)
        pos1, h1, alive1, mass1, _ = nca.rollout(
            pos, h, alive, mass, dna, dna_field, steps=cfg.t_grow
        )
        ch1, cnt1 = weighted_chamfer_loss(pos1, alive1, mass1, target)

        pos_c, h_c, alive_c, mass_c = amputate_batch(
            pos1.detach(), h1.detach(), alive1.detach(), mass1.detach()
        )
        pos2, h2, alive2, mass2, reg_births = nca.rollout(
            pos_c, h_c, alive_c, mass_c, dna, dna_field, steps=cfg.t_regrow
        )
        ch2, cnt2 = weighted_chamfer_loss(pos2, alive2, mass2, target)

        ov = (h1 - h1.clamp(-3.0, 3.0)).pow(2).mean() + (h2 - h2.clamp(-3.0, 3.0)).pow(2).mean()
        loss = ch1 + ch2 + 0.35 * l_dna + 0.15 * (cnt1 + cnt2) + 0.05 * ov

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 0.5)
        optimizer.step()
        scheduler.step()

        cur_ch = float(ch1.item() + ch2.item())
        if cur_ch < best_ch:
            best_ch = cur_ch
            best_state = {
                "encoder": {k: v.detach().cpu().clone() for k, v in encoder.state_dict().items()},
                "dna_field": {
                    k: v.detach().cpu().clone() for k, v in dna_field.state_dict().items()
                },
                "nca": {k: v.detach().cpu().clone() for k, v in nca.state_dict().items()},
            }

        if step == 1 or step % 100 == 0 or step == cfg.steps:
            elapsed = time.perf_counter() - t0
            metrics = {
                "loss": float(loss.item()),
                "dna_bce": float(l_dna.item()),
                "chamfer_grow": float(ch1.item()),
                "chamfer_regrow": float(ch2.item()),
                "cells_grown": float(alive1.sum(dim=1).mean().item()),
                "cells_regrown": float(alive2.sum(dim=1).mean().item()),
                "regrow_births": float(reg_births) / cfg.batch_size,
            }
            trackio.log(metrics, step=step)
            print(
                f"  step {step:4d}/{cfg.steps} | {elapsed:5.1f}s | loss={metrics['loss']:.4f} | "
                f"dna={metrics['dna_bce']:.3f} ch1={metrics['chamfer_grow']:.4f} "
                f"ch2={metrics['chamfer_regrow']:.4f} | (+{metrics['regrow_births']:.1f} born)",
                flush=True,
            )

    if device.type == "mps":
        torch.mps.synchronize()
    elif device.type == "cuda":
        torch.cuda.synchronize()
    train_s = time.perf_counter() - t0

    ckpt_path = run_dir / "model.pt"
    if best_state is not None:
        encoder.load_state_dict(best_state["encoder"])
        dna_field.load_state_dict(best_state["dna_field"])
        nca.load_state_dict(best_state["nca"])
    torch.save(
        {
            "config": asdict(cfg),
            "encoder": encoder.state_dict(),
            "dna_field": dna_field.state_dict(),
            "nca": nca.state_dict(),
        },
        ckpt_path,
    )

    out_png = run_dir / "eval_grid.png"
    report = evaluate_unseen(encoder, dna_field, nca, cfg, device, out_png)
    summary = {"train_seconds": round(train_s, 1), "device": str(device), "unseen": report}
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    trackio.log({"eval_grid": trackio.Image(str(out_png))}, step=cfg.steps)
    trackio.finish()

    print(f"\n=== DONE in {train_s:.1f}s | Saved {ckpt_path} & {out_png} ===", flush=True)
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
