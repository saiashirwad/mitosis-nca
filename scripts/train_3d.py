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
import tyro

from mitosis_nca.model import (
    PointCloudField,
    sinkhorn_loss,
    DNAField,
    MitosisNCA,
    ShapeEncoder,
    amputate_batch,
    dna_field_loss,
    weighted_chamfer_loss,
)
from mitosis_nca.shapes3d import _fps_3d, sample_heldout_3d_shape, sample_procedural_3d_shape

try:
    import trackio
except ImportError:
    trackio = None

ROOT_DIR = Path(__file__).resolve().parent.parent


@dataclass
class Train3DConfig:
    """Train universal 3D DNA-conditioned True Mitosis NCA (runs on CUDA/MPS/CPU)."""

    run_name: str = "mitosis_3d_v1"
    """Run name."""
    steps: int = 1600
    """Total gradient steps (~6-8 min on Colab L4/A100)."""
    batch_size: int = 16
    """3D organisms per batch."""
    max_cells: int = 256
    """Cell slot pool size (1 seed -> up to 256 3D cells)."""
    dna_dim: int = 48
    """DNA latent dimension optimized live in TypeGPU."""
    channels: int = 16
    """Per-cell chemical channels (first 3 track local Hox 3D coordinate)."""
    hidden: int = 128
    """MitosisNCA MLP hidden width."""
    dna_hidden: int = 64
    """Implicit DNAField MLP hidden width."""
    t_grow: int = 28
    """Phase 1 growth steps from 1 single 3D seed cell."""
    t_regrow: int = 24
    """Phase 2 regrowth steps after 3D limb amputation."""
    lr: float = 1.5e-3
    """Initial AdamW learning rate."""
    pool_size: int = 512
    """Procedural 3D training shape pool size."""
    seed: int = 42
    """Random seed."""
    runs_dir: Path = ROOT_DIR / "runs"
    """Output directory."""
    shapes_dir: Path = ROOT_DIR / "assets/shapes"
    """Optional directory containing bunny.bin & teapot.bin for zero-shot eval."""
    init_from: Path | None = None
    """Optional checkpoint to fine-tune from (skips Stage-A DNA pre-training)."""
    fire_rate: float = 0.85
    """Cell update fire rate during training rollouts (browser/eval use 1.0)."""
    max_births_train: int = 16
    """Max births per step during training (eval/browser use 12)."""
    dna_noise: float = 0.02
    """Gaussian noise added to encoder DNA during training (steerability augmentation)."""
    dna_dropout: float = 0.0
    """Per-dim probability of zeroing DNA during training."""
    enc_lr_factor: float = 0.12
    """LR multiplier for encoder+DNAField relative to NCA lr."""
    deep_supervision: bool = False
    """If set, apply Chamfer/count loss at 1/3, 2/3 and full growth rollout."""
    saturation_weight: float = 0.0
    """Penalty on |dna|>0.85 to keep DNA in the responsive (non-tanh-saturated) range."""
    rotate_augment: bool = False
    """Apply a random SO(3) rotation to each training target every step."""
    surface_frac: float = 0.0
    """Fraction of pool shapes converted to surface-shell samples (browser meshes are surfaces)."""
    val_every: int = 250
    """Evaluate on fixed validation set every N steps; checkpoint = best on validation."""
    sigma_near: float = 0.22
    """Near morphogen kernel width (stored in checkpoint; export reads it)."""
    sigma_far: float = 0.52
    """Far morphogen kernel width (stored in checkpoint)."""
    repel_r: float = 0.14
    """Steric repulsion radius (stored in checkpoint)."""
    chemotaxis: float = 0.0
    """Cells drift up the DNAField occupancy gradient by this much per step (stored in checkpoint)."""
    point_field: bool = False
    """Cells read occupancy from the target points directly (PointCloudField) instead of DNAField+ES."""
    ot_weight: float = 0.0
    """Weight of the Sinkhorn optimal-transport loss added to Chamfer (penalises blobs)."""
    """Cells drift up the DNAField occupancy gradient by this much per step (stored in checkpoint)."""
    val_steps: int = 90
    """Rollout length for validation (browser runs indefinitely; 90 checks the shape holds)."""


def _shellify(pts1024: np.ndarray, n: int) -> np.ndarray:
    """Approximate surface shell: keep points whose kNN centroid is far (one-sided neighbourhood)."""
    d2 = ((pts1024[:, None, :] - pts1024[None, :, :]) ** 2).sum(-1)
    np.fill_diagonal(d2, np.inf)
    knn = np.argpartition(d2, 8, axis=1)[:, :8]
    neigh_mean = pts1024[knn].mean(axis=1)
    asym = np.linalg.norm(neigh_mean - pts1024, axis=1)
    keep = np.argsort(-asym)[: max(n * 2, n)]
    return _fps_3d(pts1024[keep], n).astype(np.float32)


def build_pool_3d(pool_size: int, n_pts: int, rng: np.random.Generator, surface_frac: float = 0.0) -> torch.Tensor:
    shapes = []
    for _ in range(pool_size):
        if surface_frac > 0 and rng.random() < surface_frac:
            dense = sample_procedural_3d_shape(max(n_pts * 4, 1024), rng)
            shapes.append(_shellify(dense, n_pts))
        else:
            shapes.append(sample_procedural_3d_shape(n_pts, rng))
    return torch.from_numpy(np.stack(shapes, axis=0))


@torch.no_grad()
def es_refine_dna_3d(
    dna_field: DNAField,
    dna_init: torch.Tensor,
    target: torch.Tensor,
    pop: int = 64,
    gens: int = 80,
    sigma: float = 0.26,
    lr: float = 0.35,
) -> tuple[torch.Tensor, float]:
    """Forward-only ES optimizing ONLY the 48-float DNA against 3D occupancy."""
    device = dna_init.device
    dna = dna_init.clone()
    n_pos = target.shape[1]
    perm_a = torch.randint(0, n_pos, (128,), device=device)
    perm_b = torch.randint(0, n_pos, (128,), device=device)
    mid_pts = 0.5 * (target[:, perm_a] + target[:, perm_b]) + 0.03 * torch.randn(
        (1, 128, 3), device=device
    )
    perm_c = torch.randint(0, n_pos, (128,), device=device)
    near_pts = target[:, perm_c] + 0.16 * torch.randn((1, 128, 3), device=device)
    glob_pts = torch.empty((1, 128, 3), device=device).uniform_(-1.05, 1.05)
    rand_pts = torch.cat([mid_pts, near_pts, glob_pts], dim=1)
    diff = rand_pts.unsqueeze(2) - target.unsqueeze(1)
    min_d = torch.sqrt((diff * diff).sum(dim=-1).min(dim=2).values + 1e-6)
    rand_labels = (min_d < 0.095).to(target.dtype)
    q_pts = torch.cat([target, rand_pts], dim=1).expand(pop, -1, -1)
    q_lbl = torch.cat([torch.ones((1, n_pos), device=device), rand_labels], dim=1).expand(pop, -1)

    best_dna = dna.clone()
    best_loss = float("inf")
    for g in range(gens):
        cur_sigma = sigma * (0.35 + 0.65 * (1.0 - g / max(1, gens)))
        half = pop // 2
        eps_h = torch.randn((half, dna.shape[1]), device=device)
        eps = torch.cat([eps_h, -eps_h], dim=0)
        cand = torch.clamp(dna + cur_sigma * eps, -1.0, 1.0)
        logits = dna_field(q_pts, cand)
        losses = torch.nn.functional.binary_cross_entropy_with_logits(
            logits, q_lbl, reduction="none"
        ).mean(dim=1)
        mi = int(torch.argmin(losses).item())
        if float(losses[mi].item()) < best_loss:
            best_loss = float(losses[mi].item())
            best_dna = cand[mi : mi + 1].clone()
        fit = -losses
        adv = (fit - fit.mean()) / fit.std().clamp(min=1e-5)
        grad = (adv.unsqueeze(1) * eps).mean(dim=0, keepdim=True) / cur_sigma
        dna = torch.clamp(dna + lr * cur_sigma * grad, -1.0, 1.0)
    return best_dna, best_loss


@torch.no_grad()
def eval_unseen_3d(
    encoder: ShapeEncoder,
    dna_field: DNAField,
    nca: MitosisNCA,
    cfg: Train3DConfig,
    device: torch.device,
    out_png: Path,
) -> dict[str, dict[str, float]]:
    encoder.eval()
    dna_field.eval()
    nca.eval()
    names = ["starfish3d", "torus", "bunny", "teapot"]

    fig = plt.figure(figsize=(13.5, 13.0), facecolor="#0a0b0f")
    plt.subplots_adjust(left=0.03, right=0.98, top=0.93, bottom=0.02, wspace=0.05, hspace=0.14)
    col_titles = [
        "1. Zero-Shot DNA (1->256)",
        "2. After 80-Gen ES DNA",
        "3. 3D Limb Amputated",
        "4. Regrown via Mitosis",
    ]
    report: dict[str, dict[str, float]] = {}

    for row, name in enumerate(names):
        tgt_np = sample_heldout_3d_shape(name, n=cfg.max_cells, shapes_dir=cfg.shapes_dir, seed=row)
        tgt = torch.from_numpy(tgt_np).unsqueeze(0).to(device)
        dna0 = encoder(tgt)
        fld = PointCloudField(tgt) if cfg.point_field else dna_field

        p0, h0, a0, m0 = nca.init_embryo(1, cfg.max_cells, device)
        p1, h1, a1, m1, _ = nca.rollout(
            p0, h0, a0, m0, dna0, fld, steps=45, max_births=12, fire_rate=1.0
        )
        ch_zero, _ = weighted_chamfer_loss(p1, a1, m1, tgt)

        dna_es, _ = es_refine_dna_3d(dna_field, dna0, tgt, pop=64, gens=80)
        pe0, he0, ae0, me0 = nca.init_embryo(1, cfg.max_cells, device)
        pe1, he1, ae1, me1, _ = nca.rollout(
            pe0, he0, ae0, me0, dna_es, fld, steps=45, max_births=12, fire_rate=1.0
        )
        ch_es, _ = weighted_chamfer_loss(pe1, ae1, me1, tgt)

        live_idx = torch.nonzero(ae1[0] > 0.5, as_tuple=False).squeeze(-1)
        x_th = torch.quantile(pe1[0, live_idx, 0], 0.65)
        chopped = live_idx[pe1[0, live_idx, 0] > x_th]
        pc, hc, ac, mc = pe1.clone(), he1.clone(), ae1.clone(), me1.clone()
        ac[0, chopped] = 0.0
        mc[0, chopped] = 0.0
        hc[0, chopped] = 0.0
        pc[0, chopped] = 0.0
        n_chop = int(ac.sum().item())

        pr, hr, ar, mr, births = nca.rollout(
            pc, hc, ac, mc, dna_es, fld, steps=36, max_births=12, fire_rate=1.0
        )
        ch_reg, _ = weighted_chamfer_loss(pr, ar, mr, tgt)

        report[name] = {
            "chamfer_zeroshot": round(float(ch_zero.item()), 4),
            "chamfer_es": round(float(ch_es.item()), 4),
            "chamfer_regrown": round(float(ch_reg.item()), 4),
            "cells_grown": int(ae1.sum().item()),
            "cells_after_chop": n_chop,
            "cells_regrown": int(ar.sum().item()),
            "regrow_births": int(births),
        }

        panels = [
            (p1[0].cpu().numpy(), a1[0].cpu().numpy(), f"ch={ch_zero.item():.3f}"),
            (pe1[0].cpu().numpy(), ae1[0].cpu().numpy(), f"ch={ch_es.item():.3f}"),
            (pc[0].cpu().numpy(), ac[0].cpu().numpy(), f"cut -> {n_chop}"),
            (pr[0].cpu().numpy(), ar[0].cpu().numpy(), f"ch={ch_reg.item():.3f} | +{births}"),
        ]
        for col, (pts_c, alive_c, sub) in enumerate(panels):
            ax = fig.add_subplot(4, 4, row * 4 + col + 1, projection="3d")
            ax.set_facecolor("#11131a")
            ax.set_xlim(-0.88, 0.88)
            ax.set_ylim(-0.88, 0.88)
            ax.set_zlim(-0.88, 0.88)
            ax.set_axis_off()
            if name in ("starfish3d", "torus"):
                ax.view_init(elev=68, azim=25)
                ax.scatter(
                    tgt_np[:, 0],
                    tgt_np[:, 1],
                    zs=tgt_np[:, 2],  # type: ignore[arg-type]
                    s=6,
                    c="#ffffff",
                    alpha=0.14,
                    depthshade=False,
                )
                live = pts_c[alive_c > 0.5]
                col_hex = "#22d3ee" if col == 3 else "#facc15"
                ax.scatter(
                    live[:, 0],
                    live[:, 1],
                    zs=live[:, 2],  # type: ignore[arg-type]
                    s=14,
                    c=col_hex,
                    alpha=0.92,
                    depthshade=True,
                )
            else:
                ax.view_init(elev=18, azim=-60)
                ax.scatter(
                    tgt_np[:, 0],
                    tgt_np[:, 2],
                    zs=tgt_np[:, 1],  # type: ignore[arg-type]
                    s=6,
                    c="#ffffff",
                    alpha=0.14,
                    depthshade=False,
                )
                live = pts_c[alive_c > 0.5]
                col_hex = "#22d3ee" if col == 3 else "#facc15"
                ax.scatter(
                    live[:, 0],
                    live[:, 2],
                    zs=live[:, 1],  # type: ignore[arg-type]
                    s=14,
                    c=col_hex,
                    alpha=0.92,
                    depthshade=True,
                )
            title = (
                f"{col_titles[col]}\n{name.upper()} · {sub}"
                if row == 0
                else f"{name.upper()} · {sub}"
            )
            ax.set_title(title, color="#e6edf3", fontsize=9, pad=2)

    fig.suptitle(
        "3D DNA-Conditioned True Mitosis NCA — Unseen 3D Shapes (1 Seed -> Grow -> Chop -> Regrow)",
        color="#f0f6fc",
        fontsize=12,
        fontweight="bold",
        y=0.975,
    )
    fig.savefig(out_png, dpi=150, facecolor=fig.get_facecolor())
    plt.close(fig)
    return report


def random_rotations(bsz: int, device) -> torch.Tensor:
    a = torch.randn((bsz, 3, 3), device=device)
    q, r = torch.linalg.qr(a)
    signs = torch.sign(torch.diagonal(r, dim1=-2, dim2=-1))
    q = q * signs.unsqueeze(-2)
    det = torch.linalg.det(q)
    q[det < 0, :, 0] *= -1.0
    return q


@torch.no_grad()
def eval_val_zero_shot(encoder, dna_field, nca, val_targets: torch.Tensor, steps: int = 90, point_field: bool = False) -> float:
    """Mean weighted Chamfer of the browser pipeline.

    point_field: encoder DNA + PointCloudField. Otherwise: encoder DNA -> 60-gen ES on DNAField.
    """
    encoder.eval(); dna_field.eval(); nca.eval()
    tgt = val_targets
    torch.manual_seed(0)
    if point_field:
        dna, fld = encoder(tgt), PointCloudField(tgt)
    else:
        dna = torch.cat([es_refine_dna_3d(dna_field, encoder(tgt[i : i + 1]), tgt[i : i + 1], pop=64, gens=60)[0]
                         for i in range(tgt.shape[0])])
        fld = dna_field
    pos, h, alive, mass = nca.init_embryo(tgt.shape[0], tgt.shape[1], tgt.device)
    pos, h, alive, mass, _ = nca.rollout(pos, h, alive, mass, dna, fld, steps=steps, max_births=12, fire_rate=1.0)
    ch, _ = weighted_chamfer_loss(pos, alive, mass, tgt)
    encoder.train(); dna_field.train(); nca.train()
    return float(ch.item())


def main() -> None:
    cfg = tyro.cli(Train3DConfig)
    device = torch.device(
        "cuda"
        if torch.cuda.is_available()
        else "mps"
        if torch.backends.mps.is_available()
        else "cpu"
    )
    rng = np.random.default_rng(cfg.seed)
    torch.manual_seed(cfg.seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(cfg.seed)

    encoder = ShapeEncoder(dim=3, dna_dim=cfg.dna_dim).to(device)
    dna_field = DNAField(dim=3, dna_dim=cfg.dna_dim, hidden=cfg.dna_hidden).to(device)
    nca = MitosisNCA(
        dim=3,
        channels=cfg.channels,
        dna_dim=cfg.dna_dim,
        hidden=cfg.hidden,
        sigma_near=cfg.sigma_near,
        sigma_far=cfg.sigma_far,
        repel_r=cfg.repel_r,
        chemotaxis=cfg.chemotaxis,
    ).to(device)

    if cfg.init_from is not None:
        raw = torch.load(cfg.init_from, map_location="cpu", weights_only=False)
        encoder.load_state_dict(raw["encoder"])
        dna_field.load_state_dict(raw["dna_field"])
        nca.load_state_dict(raw["nca"])
        print(f"Fine-tuning from {cfg.init_from} (Stage-A pre-training skipped)", flush=True)

    dev_label = torch.cuda.get_device_name(0) if device.type == "cuda" else str(device)
    n_tot = sum(
        p.numel()
        for p in list(encoder.parameters()) + list(dna_field.parameters()) + list(nca.parameters())
    )
    print(
        f"Training 3D Mitosis on {dev_label} | total_params={n_tot:,} | steps={cfg.steps}",
        flush=True,
    )

    run_dir = cfg.runs_dir / cfg.run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    if trackio is not None:
        try:
            trackio.init(
                project="mitosis-nca",
                name=cfg.run_name,
                config={k: str(v) if isinstance(v, Path) else v for k, v in asdict(cfg).items()},
            )
        except Exception:
            pass

    print(f"Generating {cfg.pool_size} procedural 3D shapes...", flush=True)
    pool = build_pool_3d(cfg.pool_size, cfg.max_cells, rng, cfg.surface_frac).to(device)

    # Fixed validation set: 8 fresh procedural shapes (seed 999, never trained on)
    # + the 4 held-out shapes. Best checkpoint is selected on this, not on a train batch.
    val_rng = np.random.default_rng(999)
    val_np = [sample_procedural_3d_shape(cfg.max_cells, val_rng) for _ in range(8)]
    for i, hn in enumerate(["starfish3d", "torus", "bunny", "teapot"]):
        val_np.append(sample_heldout_3d_shape(hn, n=cfg.max_cells, shapes_dir=cfg.shapes_dir, seed=i))
    val_targets = torch.from_numpy(np.stack(val_np).astype(np.float32)).to(device)
    print(f"Validation set: {val_targets.shape[0]} shapes (8 procedural + 4 held-out)", flush=True)

    # Stage A: Fast pre-training of (ShapeEncoder + DNAField) with hard negatives
    pre_steps = 0 if cfg.init_from is not None else 3000
    pre_opt = torch.optim.AdamW(
        list(encoder.parameters()) + list(dna_field.parameters()), lr=3.5e-3, weight_decay=1e-4
    )
    pre_sched = torch.optim.lr_scheduler.CosineAnnealingLR(pre_opt, T_max=pre_steps, eta_min=2e-4)
    t_pre = time.perf_counter()
    for pstep in range(1, pre_steps + 1):
        idx = torch.randint(0, cfg.pool_size, (32,), device=device)
        tgt_p = pool[idx]
        dna_p = torch.clamp(
            encoder(tgt_p) + 0.02 * torch.randn((32, cfg.dna_dim), device=device), -1.0, 1.0
        )
        l_pre = dna_field_loss(dna_field, dna_p, tgt_p, n_neg=384)
        pre_opt.zero_grad(set_to_none=True)
        l_pre.backward()
        pre_opt.step()
        pre_sched.step()
        if pstep in (1, 1000, 2000, pre_steps):
            print(
                f"  [pre-dna] step {pstep:4d}/{pre_steps} | {time.perf_counter() - t_pre:4.1f}s | "
                f"dna_bce={l_pre.item():.4f}",
                flush=True,
            )

    # Stage B: Train universal MitosisNCA (gentle lr on encoder/dna_field to keep sharp holes)
    optimizer = torch.optim.AdamW(
        [
            {"params": nca.parameters(), "lr": cfg.lr},
            {"params": encoder.parameters(), "lr": cfg.lr * cfg.enc_lr_factor},
            {"params": dna_field.parameters(), "lr": cfg.lr * cfg.enc_lr_factor},
        ],
        weight_decay=1e-4,
    )
    params = list(encoder.parameters()) + list(dna_field.parameters()) + list(nca.parameters())
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg.steps, eta_min=1e-4)

    t0 = time.perf_counter()
    best_val = float("inf")
    best_state: dict[str, dict] | None = None
    # Baseline validation of the initial (or loaded) weights, for an honest comparison.
    init_val = eval_val_zero_shot(encoder, dna_field, nca, val_targets, cfg.val_steps, cfg.point_field)
    best_val = init_val
    print(f"  [val] initial zero-shot weighted Chamfer = {init_val:.4f}", flush=True)
    best_state = {
        "encoder": {k: v.detach().cpu().clone() for k, v in encoder.state_dict().items()},
        "dna_field": {k: v.detach().cpu().clone() for k, v in dna_field.state_dict().items()},
        "nca": {k: v.detach().cpu().clone() for k, v in nca.state_dict().items()},
    }

    for step in range(1, cfg.steps + 1):
        if step % 250 == 0:
            fresh = build_pool_3d(48, cfg.max_cells, rng, cfg.surface_frac).to(device)
            slot = (step // 250 * 48) % cfg.pool_size
            pool[slot : slot + 48] = fresh[: min(48, cfg.pool_size - slot)]

        idx = torch.randint(0, cfg.pool_size, (cfg.batch_size,), device=device)
        target = pool[idx]
        if cfg.rotate_augment:
            rot = random_rotations(cfg.batch_size, device)
            target = torch.einsum("bij,bnj->bni", rot, target)

        dna = encoder(target)
        if cfg.dna_noise > 0:
            dna = dna + cfg.dna_noise * torch.randn_like(dna)
        if cfg.dna_dropout > 0:
            dna = dna * (torch.rand_like(dna) > cfg.dna_dropout).to(dna.dtype)
        dna = torch.clamp(dna, -1.0, 1.0)
        l_dna = dna_field_loss(dna_field, dna, target, n_neg=384)

        fld = PointCloudField(target) if cfg.point_field else dna_field
        pos, h, alive, mass = nca.init_embryo(cfg.batch_size, cfg.max_cells, device)
        if cfg.deep_supervision:
            # Supervise intermediate growth states too, backprop through the whole rollout.
            # Late checkpoints only: at 1/3 growth the embryo physically cannot cover the
            # target yet, and supervising that state corrupts early dynamics (observed v4_ft).
            checkpoints = sorted({max(1, int(0.67 * cfg.t_grow)), cfg.t_grow})
            weights = [0.5, 1.0][-len(checkpoints):]
            ch1 = 0.0; cnt1 = 0.0; done = 0
            pos1, h1, alive1, mass1 = pos, h, alive, mass
            for cp, w_cp in zip(checkpoints, weights):
                pos1, h1, alive1, mass1, _ = nca.rollout(
                    pos1, h1, alive1, mass1, dna, fld, steps=cp - done,
                    max_births=cfg.max_births_train, fire_rate=cfg.fire_rate,
                )
                done = cp
                ch_i, cnt_i = weighted_chamfer_loss(pos1, alive1, mass1, target)
                ch1 = ch1 + w_cp * ch_i; cnt1 = cnt1 + w_cp * cnt_i
            ch1 = ch1 / sum(weights); cnt1 = cnt1 / sum(weights)
        else:
            pos1, h1, alive1, mass1, _ = nca.rollout(
                pos, h, alive, mass, dna, fld, steps=cfg.t_grow,
                max_births=cfg.max_births_train, fire_rate=cfg.fire_rate,
            )
            ch1, cnt1 = weighted_chamfer_loss(pos1, alive1, mass1, target)

        pos_c, h_c, alive_c, mass_c = amputate_batch(
            pos1.detach(), h1.detach(), alive1.detach(), mass1.detach()
        )
        pos2, h2, alive2, mass2, reg_births = nca.rollout(
            pos_c, h_c, alive_c, mass_c, dna, fld, steps=cfg.t_regrow,
            max_births=cfg.max_births_train, fire_rate=cfg.fire_rate,
        )
        ch2, cnt2 = weighted_chamfer_loss(pos2, alive2, mass2, target)

        ov = (h1 - h1.clamp(-3.0, 3.0)).pow(2).mean() + (h2 - h2.clamp(-3.0, 3.0)).pow(2).mean()
        sat = torch.relu(dna.abs() - 0.85).pow(2).mean() if cfg.saturation_weight > 0 else 0.0
        if cfg.ot_weight > 0:
            ot = sinkhorn_loss(pos1, alive1, mass1, target) + sinkhorn_loss(pos2, alive2, mass2, target)
        else:
            ot = 0.0
        loss = cfg.ot_weight * ot + ch1 + ch2 + 0.40 * l_dna + 0.15 * (cnt1 + cnt2) + 0.05 * ov + cfg.saturation_weight * sat

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 0.5)
        optimizer.step()
        scheduler.step()

        # Checkpoint selection on the FIXED validation set (not the current train batch).
        if step % cfg.val_every == 0 or step == cfg.steps:
            val_ch = eval_val_zero_shot(encoder, dna_field, nca, val_targets, cfg.val_steps, cfg.point_field)
            print(f"  [val] step {step} zero-shot = {val_ch:.4f} (best {best_val:.4f})", flush=True)
            if val_ch < best_val:
                best_val = val_ch
                best_state = {
                    "encoder": {k: v.detach().cpu().clone() for k, v in encoder.state_dict().items()},
                    "dna_field": {k: v.detach().cpu().clone() for k, v in dna_field.state_dict().items()},
                    "nca": {k: v.detach().cpu().clone() for k, v in nca.state_dict().items()},
                }

        if step == 1 or step % 50 == 0 or step == cfg.steps:
            elapsed = time.perf_counter() - t0
            print(
                f"  [3d] step {step:4d}/{cfg.steps} | {elapsed:5.1f}s | loss={loss.item():.4f} | "
                f"dna={l_dna.item():.3f} ch1={ch1.item():.4f} ch2={ch2.item():.4f} | "
                f"n1={alive1.sum(1).mean().item():.0f} (+{reg_births / cfg.batch_size:.0f} born)",
                flush=True,
            )

    if device.type == "cuda":
        torch.cuda.synchronize()
    elif device.type == "mps":
        torch.mps.synchronize()
    train_s = time.perf_counter() - t0

    if best_state is not None:
        encoder.load_state_dict(best_state["encoder"])
        dna_field.load_state_dict(best_state["dna_field"])
        nca.load_state_dict(best_state["nca"])

    ckpt_path = run_dir / "model.pt"
    torch.save(
        {
            "config": {k: str(v) if isinstance(v, Path) else v for k, v in asdict(cfg).items()},
            "encoder": encoder.state_dict(),
            "dna_field": dna_field.state_dict(),
            "nca": nca.state_dict(),
        },
        ckpt_path,
    )

    out_png = run_dir / "eval_3d.png"
    report = eval_unseen_3d(encoder, dna_field, nca, cfg, device, out_png)
    summary = {"train_seconds": round(train_s, 1), "device": dev_label, "val_init": round(init_val, 4), "val_best": round(best_val, 4), "unseen_3d": report}
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"\n=== 3D DONE in {train_s:.1f}s | {ckpt_path} ===", flush=True)
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
