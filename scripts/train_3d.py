from __future__ import annotations

import json
import math
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
import tyro

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bench  # noqa: E402
import fit_cache  # noqa: E402
from check_overlap import BenchGuard  # noqa: E402

from mitosis_nca.model import (  # noqa: E402
    DNAField,
    MitosisNCA,
    PointCloudField,
    ShapeEncoder,
    amputate_batch,
    dna_field_loss,
    sinkhorn_loss,
    weighted_chamfer_loss,
)
from mitosis_nca.shapes3d import _fps_3d, sample_procedural_3d_shape  # noqa: E402
from mitosis_nca.shapes3d_broad import sample_broad_3d_shape  # noqa: E402

try:  # noqa: E402
    import trackio
except ImportError:
    trackio = None

ROOT_DIR = Path(__file__).resolve().parent.parent
VAL_SEED = 999_001
"""Validation shapes: procedural-only RNG stream, never equal to a train seed or a bench test seed."""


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
    lr_chemo: float = 0.0
    """Opt-in multi-scale chemotaxis strength (probe radii 0.3, 0.6); stored in checkpoint."""
    fill_attract: float = 0.0
    """Opt-in attraction to under-filled tissue strength; stored in checkpoint."""
    fill_rho: float = 3.0
    """Cell density counted as filled for fill_attract."""
    fill_k: int = 32
    """Random probe points per step for fill_attract (stored in checkpoint)."""
    fill_gate: float = 0.0
    """fill_attract gate: scale the pull by (1 - own field occupancy) (stored in checkpoint)."""
    save_every: int = 0
    """If > 0, also save the *current* (not best-val) weights to model_step<N>.pt every N steps."""
    point_field: bool = False
    """Cells read occupancy from the target points directly (PointCloudField) instead of DNAField+ES."""
    ot_weight: float = 0.0
    """Weight of the Sinkhorn optimal-transport loss added to Chamfer (penalises blobs)."""
    """Cells drift up the DNAField occupancy gradient by this much per step (stored in checkpoint)."""
    death_p: float = 0.0
    """Apoptosis: a cell dies when field occupancy at its position stays below this for death_k steps (0 = off)."""
    death_k: int = 6
    """Consecutive low-occupancy steps before a cell dies."""
    death_logit: bool = False
    """Also learn a per-cell death logit (extra zero-init head; init-from loads with strict=False)."""
    length_scale: float | None = None
    """Physics length scale; None -> (256 / max_cells)^(1/3) (1.0 at 256). Stored in the checkpoint."""
    n_input: int = 256
    """Points the encoder / point field / DNA loss see (the browser input); targets have max_cells."""
    grad_checkpoint: bool = False
    """Recompute each NCA tick in backward (needed for 1024 cells; ~+30% time, far less memory)."""
    val_steps: int = 90
    """Rollout length for validation (browser runs indefinitely; 90 checks the shape holds)."""
    n_val: int = 12
    """Procedural validation shapes (drawn from VAL_SEED; held-out/test shapes are never in validation)."""
    bench_seeds: int = 1
    """Seeds for the end-of-training bench (scripts/bench.py pipeline); 0 skips it."""
    fit_frac: float = 0.0
    """Fraction of each batch whose NCA field probe is a cached, frozen *browser-fitted* DNAField."""
    fit_pool: int = 512
    """Number of shapes whose genome fit (bench.fit_genome recipe) is cached for fit_frac."""
    fit_steps: int = 600
    """Adam steps of the cached genome fit (browser recipe)."""
    fit_cache: str = ""
    """Cache name -> runs/cache/<name>.pt (default: derived from init_from, fit_pool, seed)."""
    fit_val: bool = False
    """Validate with the fitted-field pipeline (fit_steps fit per val shape) instead of ES/points."""
    broad_frac: float = 0.0
    """Fraction of shapes from the broad families (shapes3d_broad.py). 0 = old 5 families only."""
    online_data: bool = False
    """Fresh shapes every step (background thread) instead of sampling the fixed pool."""
    bench_guard: float = 0.0
    """If > 0, reject broad-family shapes within this many noise floors of any bench test shape
    (scripts/check_overlap.py BenchGuard). 0 = off."""
    n_val_broad: int = 0
    """Extra validation shapes from the broad families (half surface), own RNG stream."""
    lr_min: float | None = None
    """Cosine floor as a fraction-preserving absolute lr for the NCA group (all groups scale by
    lr_min/lr). None = legacy CosineAnnealingLR with eta_min=1e-4 on every group."""
    select_best: bool = True
    """Save the best-val state as model.pt (legacy). False: model.pt is the last step; the best-val
    state is always also saved as best.pt."""
    save_every: int = 0
    """Also save ckpt_step<N>/model.pt every N steps (0 = off)."""
    seed_inside: bool = False
    """Seed the embryo at the input point nearest the input centroid (train and val)."""
    offshape_weight: float = 0.0
    """C9b: weight of an extra hinge loss on the cell -> nearest-target distance (0 = off)."""
    offshape_tau: float = 0.08
    """Hinge threshold: cells within tau of a target point are free (~256-point spacing)."""


def _shellify(pts1024: np.ndarray, n: int) -> np.ndarray:
    """Approximate surface shell: keep points whose kNN centroid is far (one-sided neighbourhood)."""
    d2 = ((pts1024[:, None, :] - pts1024[None, :, :]) ** 2).sum(-1)
    np.fill_diagonal(d2, np.inf)
    knn = np.argpartition(d2, 8, axis=1)[:, :8]
    neigh_mean = pts1024[knn].mean(axis=1)
    asym = np.linalg.norm(neigh_mean - pts1024, axis=1)
    keep = np.argsort(-asym)[: max(n * 2, n)]
    return _fps_3d(pts1024[keep], n).astype(np.float32)


def gen_shape_3d(
    n_pts: int,
    rng: np.random.Generator,
    surface_frac: float = 0.0,
    broad_frac: float = 0.0,
    guard: BenchGuard | None = None,
) -> np.ndarray:
    """One training shape. With broad_frac=0 the RNG stream matches the original pool builder."""
    surface = surface_frac > 0 and rng.random() < surface_frac
    if broad_frac > 0 and rng.random() < broad_frac:
        for _ in range(12):
            shape = sample_broad_3d_shape(n_pts, rng, surface=surface)
            if guard is None or not guard.too_close(shape):
                return shape
        raise RuntimeError("bench guard rejected 12 broad shapes in a row")
    if surface:
        return _shellify(sample_procedural_3d_shape(max(n_pts * 4, 1024), rng), n_pts)
    return sample_procedural_3d_shape(n_pts, rng)


def build_pool_3d(
    pool_size: int,
    n_pts: int,
    rng: np.random.Generator,
    surface_frac: float = 0.0,
    broad_frac: float = 0.0,
    guard: BenchGuard | None = None,
) -> torch.Tensor:
    shapes = [gen_shape_3d(n_pts, rng, surface_frac, broad_frac, guard) for _ in range(pool_size)]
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


def offshape_loss(
    pos: torch.Tensor, alive: torch.Tensor, target: torch.Tensor, tau: float
) -> torch.Tensor:
    """Mean over living cells of relu(distance to nearest target point - tau).

    Uses `alive` (not mass) like the stray term: it moves cells spatially without sending a
    division-killing gradient into div_logit.
    """
    d = torch.cdist(pos, target).min(dim=2).values  # (B, N)
    hinge = torch.relu(d - tau) * alive
    return (hinge.sum(dim=1) / alive.sum(dim=1).clamp(min=1.0)).mean()


def random_rotations(bsz: int, device) -> torch.Tensor:
    a = torch.randn((bsz, 3, 3), device=device)
    q, r = torch.linalg.qr(a)
    signs = torch.sign(torch.diagonal(r, dim1=-2, dim2=-1))
    q = q * signs.unsqueeze(-2)
    det = torch.linalg.det(q)
    q[det < 0, :, 0] *= -1.0
    return q


@torch.no_grad()
def centroid_seed(inp: torch.Tensor) -> torch.Tensor:
    """(B, D) seed positions: the input point nearest each shape's centroid (bench 'centroid')."""
    c = inp.mean(dim=1, keepdim=True)
    return inp[torch.arange(inp.shape[0]), torch.cdist(c, inp).squeeze(1).argmin(dim=1)]


@torch.no_grad()
def eval_val_zero_shot(encoder, dna_field, nca, val_targets: torch.Tensor, steps: int = 90,
                       point_field: bool = False, n_input: int = 256, births: int = 12,
                       seed_inside: bool = False) -> float:
    """Mean weighted Chamfer of the browser pipeline.

    point_field: encoder DNA + PointCloudField. Otherwise: encoder DNA -> 60-gen ES on DNAField.
    """
    encoder.eval(); dna_field.eval(); nca.eval()
    tgt = val_targets
    inp = tgt[:, :n_input]  # val shapes are iid-ish samples: the first n_input points are the input
    with bench.preserve_rng():  # fixed val randomness must not reset the training RNG stream
        torch.manual_seed(0)
        if point_field:
            dna, fld = encoder(inp), PointCloudField(inp)
        else:
            dna = torch.cat([es_refine_dna_3d(dna_field, encoder(inp[i : i + 1]), inp[i : i + 1], pop=64, gens=60)[0]
                             for i in range(tgt.shape[0])])
            fld = dna_field
        sp = centroid_seed(inp) if seed_inside else None
        pos, h, alive, mass = nca.init_embryo(tgt.shape[0], tgt.shape[1], tgt.device, seed_pos=sp)
        pos, h, alive, mass, _ = nca.rollout(pos, h, alive, mass, dna, fld, steps=steps, max_births=births, fire_rate=1.0)
        ch, _ = weighted_chamfer_loss(pos, alive, mass, tgt)
    encoder.train(); dna_field.train(); nca.train()
    return float(ch.item())


@torch.no_grad()
def eval_val_fitted(encoder, nca, fit: dict, val_targets: torch.Tensor, steps: int = 90) -> float:
    """Weighted Chamfer of the browser pipeline: grow on each val shape's *fitted* field and z."""
    encoder.eval(); nca.eval()
    k = val_targets.shape[0]
    fld = fit_cache.BatchedDNAField(fit["params"])
    z = fit["z"]
    with bench.preserve_rng():
        pos, h, alive, mass = nca.init_embryo(k, val_targets.shape[1], val_targets.device)
        pos, h, alive, mass, _ = nca.rollout(pos, h, alive, mass, z, fld, steps=steps, max_births=12, fire_rate=1.0)
        ch, _ = weighted_chamfer_loss(pos, alive, mass, val_targets)
    encoder.train(); nca.train()
    return float(ch.item())


def fit_val_set(encoder, dna_field, val_targets: torch.Tensor, steps: int) -> dict:
    with bench.preserve_rng():
        torch.manual_seed(0)
        encoder.eval()
        with torch.no_grad():
            z0 = encoder(val_targets)
        encoder.train()
        params, z = fit_cache.fit_genomes_batched(dna_field, z0, val_targets, steps)
    return {"params": params, "z": z}


def main() -> None:
    cfg = tyro.cli(Train3DConfig)
    device = torch.device(
        "cuda"
        if torch.cuda.is_available()
        else "mps"
        if torch.backends.mps.is_available()
        else "cpu"
    )
    if cfg.length_scale is None:
        cfg.length_scale = (256 / cfg.max_cells) ** (1 / 3)
    b_scale = cfg.max_cells / 256  # births per tick scale with N so growth takes the same ticks
    births_train = round(cfg.max_births_train * b_scale)
    births_eval = round(12 * b_scale)
    assert cfg.max_cells == 256 or not (cfg.fit_frac > 0 or cfg.fit_val), "fit cache is 256-only"
    assert cfg.seed != VAL_SEED and cfg.seed not in bench.TEST_SEED_RANGE, "seed collides with val/test"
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
        lr_chemo=cfg.lr_chemo,
        fill_attract=cfg.fill_attract,
        fill_rho=cfg.fill_rho,
        fill_k=cfg.fill_k,
        fill_gate=cfg.fill_gate,
        death_p=cfg.death_p,
        death_k=cfg.death_k,
        death_logit=cfg.death_logit,
        length_scale=cfg.length_scale,
    ).to(device)

    if cfg.init_from is not None:
        raw = torch.load(cfg.init_from, map_location="cpu", weights_only=False)
        encoder.load_state_dict(raw["encoder"])
        dna_field.load_state_dict(raw["dna_field"])
        missing, unexpected = nca.load_state_dict(raw["nca"], strict=False)
        assert not unexpected and all(k.startswith("death_head") for k in missing), (missing, unexpected)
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

    guard = BenchGuard(cfg.bench_guard) if cfg.bench_guard > 0 else None
    # Online mode on a fine-tune never needs the pool (Stage A is skipped), so do not build it.
    pool = None
    if not (cfg.online_data and cfg.init_from is not None):
        print(f"Generating {cfg.pool_size} procedural 3D shapes...", flush=True)
        pool = build_pool_3d(
            cfg.pool_size, cfg.max_cells, rng, cfg.surface_frac, cfg.broad_frac, guard
        ).to(device)
    gen_rng = np.random.default_rng([cfg.seed, 1])  # own stream: used only by the producer thread
    gen_wait = 0.0
    gen_pool = ThreadPoolExecutor(max_workers=1)

    def make_batch() -> torch.Tensor:
        t_g = time.perf_counter()
        b = [gen_shape_3d(cfg.max_cells, gen_rng, cfg.surface_frac, cfg.broad_frac, guard)
             for _ in range(cfg.batch_size)]
        make_batch.last_s = time.perf_counter() - t_g  # type: ignore[attr-defined]
        return torch.from_numpy(np.stack(b).astype(np.float32))

    next_batch = gen_pool.submit(make_batch) if cfg.online_data else None
    gen_s: list[float] = []

    # Fixed validation set: fresh procedural shapes only (VAL_SEED stream, disjoint from the train
    # pool seed and from the bench test set). Held-out / test shapes are never used for selection.
    val_rng = np.random.default_rng(VAL_SEED)
    val_np = [sample_procedural_3d_shape(cfg.max_cells, val_rng) for _ in range(cfg.n_val)]
    if cfg.n_val_broad > 0:
        vb_rng = np.random.default_rng([VAL_SEED, 1])
        val_np += [sample_broad_3d_shape(cfg.max_cells, vb_rng, surface=bool(i % 2))
                   for i in range(cfg.n_val_broad)]
    val_targets = torch.from_numpy(np.stack(val_np).astype(np.float32)).to(device)
    print(f"Validation set: {val_targets.shape[0]} procedural shapes (seed {VAL_SEED}, "
          f"{cfg.n_val_broad} broad)", flush=True)

    # Cached browser-fitted fields (frozen) for a fraction of each batch; fit once, reuse across runs.
    fit_data = None
    if cfg.fit_frac > 0:
        assert cfg.init_from is not None, "fit cache needs a trained encoder/DNAField (--init-from)"
        crng = np.random.default_rng(cfg.seed + 1)  # disjoint from the train pool, val and test seeds
        ctg = build_pool_3d(cfg.fit_pool, cfg.max_cells, crng, cfg.surface_frac).to(device)
        if cfg.rotate_augment:
            with bench.preserve_rng():
                torch.manual_seed(cfg.seed + 2)
                ctg = torch.einsum("bij,bnj->bni", random_rotations(cfg.fit_pool, device), ctg)
        meta = {"init_from": str(cfg.init_from), "n": cfg.fit_pool, "seed": cfg.seed,
                "steps": cfg.fit_steps, "surface_frac": cfg.surface_frac,
                "rotate": cfg.rotate_augment, "max_cells": cfg.max_cells}
        name = cfg.fit_cache or f"fit_{Path(cfg.init_from).parent.name}_{cfg.fit_pool}_s{cfg.seed}"
        encoder.eval()
        fit_data = fit_cache.build_fit_cache(
            ROOT_DIR / "runs/cache" / f"{name}.pt", meta, encoder, dna_field, ctg, cfg.fit_steps
        )
        encoder.train()
        fit_data = {
            "targets": fit_data["targets"].to(device), "z": fit_data["z"].to(device),
            "params": [p.to(device) for p in fit_data["params"]],
        }
    val_fit = None
    if cfg.fit_val:
        val_fit = fit_val_set(encoder, dna_field, val_targets, cfg.fit_steps)
        print(f"  [val] fitted {val_targets.shape[0]} val genomes ({cfg.fit_steps} steps)", flush=True)

    def run_val() -> float:
        nonlocal val_fit
        if cfg.fit_val:
            if cfg.enc_lr_factor > 0:  # field weights drift, so the val fits go stale
                val_fit = fit_val_set(encoder, dna_field, val_targets, cfg.fit_steps)
            return eval_val_fitted(encoder, nca, val_fit, val_targets, cfg.val_steps)
        return eval_val_zero_shot(
            encoder, dna_field, nca, val_targets, cfg.val_steps, cfg.point_field,
            cfg.n_input, births_eval, cfg.seed_inside,
        )

    # Stage A: Fast pre-training of (ShapeEncoder + DNAField) with hard negatives
    pre_steps = 0 if cfg.init_from is not None else 3000
    pre_opt = torch.optim.AdamW(
        list(encoder.parameters()) + list(dna_field.parameters()), lr=3.5e-3, weight_decay=1e-4
    )
    pre_sched = torch.optim.lr_scheduler.CosineAnnealingLR(pre_opt, T_max=pre_steps, eta_min=2e-4)
    t_pre = time.perf_counter()
    for pstep in range(1, pre_steps + 1):
        assert pool is not None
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
    if cfg.lr_min is None:
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg.steps, eta_min=1e-4)
    else:  # all groups scale by the same cosine factor from 1 to lr_min/lr
        floor = cfg.lr_min / cfg.lr
        scheduler = torch.optim.lr_scheduler.LambdaLR(
            optimizer,
            lambda s: floor + (1 - floor) * 0.5 * (1 + math.cos(math.pi * min(s, cfg.steps) / cfg.steps)),  # noqa: E501
        )

    def snapshot() -> dict[str, dict]:
        return {
            "encoder": {k: v.detach().cpu().clone() for k, v in encoder.state_dict().items()},
            "dna_field": {k: v.detach().cpu().clone() for k, v in dna_field.state_dict().items()},
            "nca": {k: v.detach().cpu().clone() for k, v in nca.state_dict().items()},
        }

    def save_ckpt(path: Path, state: dict[str, dict]) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {"config": {k: str(v) if isinstance(v, Path) else v for k, v in asdict(cfg).items()}, **state},  # noqa: E501
            path,
        )

    t0 = time.perf_counter()
    best_val = float("inf")
    best_state: dict[str, dict] | None = None
    # Baseline validation of the initial (or loaded) weights, for an honest comparison.
    init_val = run_val()
    best_val = init_val
    print(f"  [val] initial zero-shot weighted Chamfer = {init_val:.4f}", flush=True)
    best_state = snapshot()

    for step in range(1, cfg.steps + 1):
        n_fit = round(cfg.fit_frac * cfg.batch_size) if fit_data is not None else 0
        if cfg.online_data:
            t_w = time.perf_counter()
            assert next_batch is not None
            target = next_batch.result().to(device)[: cfg.batch_size - n_fit]
            gen_wait += time.perf_counter() - t_w
            gen_s.append(make_batch.last_s)  # type: ignore[attr-defined]
            next_batch = gen_pool.submit(make_batch)
        else:
            assert pool is not None
            if step % 250 == 0:
                fresh = build_pool_3d(
                    48, cfg.max_cells, rng, cfg.surface_frac, cfg.broad_frac, guard
                ).to(device)
                slot = (step // 250 * 48) % cfg.pool_size
                pool[slot : slot + 48] = fresh[: min(48, cfg.pool_size - slot)]
            idx = torch.randint(0, cfg.pool_size, (cfg.batch_size - n_fit,), device=device)
            target = pool[idx]
        if cfg.rotate_augment:
            rot = random_rotations(cfg.batch_size - n_fit, device)
            target = torch.einsum("bij,bnj->bni", rot, target)

        if cfg.max_cells > cfg.n_input:  # encoder / field see the browser-sized input, loss sees all N
            inp_in = target[:, torch.randperm(cfg.max_cells, device=device)[: cfg.n_input]]
        else:
            inp_in = target
        dna = encoder(inp_in)
        if cfg.dna_noise > 0:
            dna = dna + cfg.dna_noise * torch.randn_like(dna)
        if cfg.dna_dropout > 0:
            dna = dna * (torch.rand_like(dna) > cfg.dna_dropout).to(dna.dtype)
        dna = torch.clamp(dna, -1.0, 1.0)
        l_dna = dna_field_loss(dna_field, dna, inp_in, n_neg=384)

        fld = PointCloudField(inp_in) if cfg.point_field else dna_field
        if n_fit > 0:  # first n_fit items: frozen fitted field + fitted z (what the browser has)
            ci = torch.randint(0, fit_data["targets"].shape[0], (n_fit,), device=device)
            fitted = fit_cache.BatchedDNAField([p[ci] for p in fit_data["params"]])
            fld = fit_cache.MixedField(fitted, fld, n_fit)
            target = torch.cat([fit_data["targets"][ci], target], dim=0)
            dna = torch.cat([fit_data["z"][ci], dna], dim=0)
        sp = centroid_seed(inp_in) if cfg.seed_inside else None
        pos, h, alive, mass = nca.init_embryo(cfg.batch_size, cfg.max_cells, device, seed_pos=sp)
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
                    max_births=births_train, fire_rate=cfg.fire_rate,
                    checkpoint=cfg.grad_checkpoint,
                )
                done = cp
                ch_i, cnt_i = weighted_chamfer_loss(pos1, alive1, mass1, target)
                ch1 = ch1 + w_cp * ch_i; cnt1 = cnt1 + w_cp * cnt_i
            ch1 = ch1 / sum(weights); cnt1 = cnt1 / sum(weights)
        else:
            pos1, h1, alive1, mass1, _ = nca.rollout(
                pos, h, alive, mass, dna, fld, steps=cfg.t_grow,
                max_births=births_train, fire_rate=cfg.fire_rate, checkpoint=cfg.grad_checkpoint,
            )
            ch1, cnt1 = weighted_chamfer_loss(pos1, alive1, mass1, target)

        pos_c, h_c, alive_c, mass_c = amputate_batch(
            pos1.detach(), h1.detach(), alive1.detach(), mass1.detach()
        )
        pos2, h2, alive2, mass2, reg_births = nca.rollout(
            pos_c, h_c, alive_c, mass_c, dna, fld, steps=cfg.t_regrow,
            max_births=births_train, fire_rate=cfg.fire_rate, checkpoint=cfg.grad_checkpoint,
        )
        ch2, cnt2 = weighted_chamfer_loss(pos2, alive2, mass2, target)

        ov = (h1 - h1.clamp(-3.0, 3.0)).pow(2).mean() + (h2 - h2.clamp(-3.0, 3.0)).pow(2).mean()
        sat = torch.relu(dna.abs() - 0.85).pow(2).mean() if cfg.saturation_weight > 0 else 0.0
        if cfg.ot_weight > 0:
            ot = sinkhorn_loss(pos1, alive1, mass1, target) + sinkhorn_loss(pos2, alive2, mass2, target)
        else:
            ot = 0.0
        if cfg.offshape_weight > 0:
            off = offshape_loss(pos1, alive1, target, cfg.offshape_tau) + offshape_loss(
                pos2, alive2, target, cfg.offshape_tau
            )
        else:
            off = torch.zeros((), device=device)
        loss = cfg.offshape_weight * off + cfg.ot_weight * ot + ch1 + ch2 + 0.40 * l_dna + 0.15 * (cnt1 + cnt2) + 0.05 * ov + cfg.saturation_weight * sat

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 0.5)
        optimizer.step()
        scheduler.step()

        # Checkpoint selection on the FIXED validation set (not the current train batch).
        if step % cfg.val_every == 0 or step == cfg.steps:
            val_ch = run_val()
            print(f"  [val] step {step} zero-shot = {val_ch:.4f} (best {best_val:.4f})", flush=True)
            if val_ch < best_val:
                best_val = val_ch
                best_state = snapshot()
                save_ckpt(run_dir / "best.pt", best_state)
        if cfg.save_every and step % cfg.save_every == 0:
            save_ckpt(run_dir / f"ckpt_step{step}" / "model.pt", snapshot())

        if cfg.save_every > 0 and step % cfg.save_every == 0:
            torch.save(
                {
                    "config": {k: str(v) if isinstance(v, Path) else v for k, v in asdict(cfg).items()},
                    "encoder": encoder.state_dict(),
                    "dna_field": dna_field.state_dict(),
                    "nca": nca.state_dict(),
                },
                run_dir / f"model_step{step}.pt",
            )

        if step == 1 or step % 50 == 0 or step == cfg.steps:
            elapsed = time.perf_counter() - t0
            print(
                f"  [3d] step {step:4d}/{cfg.steps} | {elapsed:5.1f}s | loss={loss.item():.4f} | "
                f"dna={l_dna.item():.3f} ch1={ch1.item():.4f} ch2={ch2.item():.4f} off={off.detach().item():.4f} | "
                f"n1={alive1.sum(1).mean().item():.0f} (+{reg_births / cfg.batch_size:.0f} born)"
                + (f" | gen={np.mean(gen_s):.3f}s/batch wait={gen_wait:.1f}s" if gen_s else ""),
                flush=True,
            )

    if device.type == "cuda":
        torch.cuda.synchronize()
    elif device.type == "mps":
        torch.mps.synchronize()
    train_s = time.perf_counter() - t0

    if cfg.select_best and best_state is not None:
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

    report = None
    if cfg.bench_seeds > 0:  # shipped-pipeline bench (fit 600 -> 90 steps, dense reference + noise floor)
        for m in (encoder, dna_field, nca):
            m.eval()
        mods = bench.Models(
            encoder, dna_field, nca, {"max_cells": cfg.max_cells, "length_scale": cfg.length_scale}
        )
        opts = bench.RunOpts(
            field_mode="points" if cfg.point_field else "fit",
            seed_mode="centroid" if cfg.seed_inside else "origin",
        )
        report = bench.run_bench(mods, cfg.bench_seeds, opts)
        (run_dir / "bench.json").write_text(json.dumps(report, indent=1) + "\n")
        print(bench.format_table(report), flush=True)
    gen_pool.shutdown(wait=False, cancel_futures=True)
    summary = {"gen_s_per_batch": round(float(np.mean(gen_s)), 4) if gen_s else None,
               "gen_wait_total_s": round(gen_wait, 2),
               "guard_rejected": f"{guard.n_rejected}/{guard.n_checked}" if guard else None,
               "train_seconds": round(train_s, 1), "device": dev_label, "val_init": round(init_val, 4),
               "val_best": round(best_val, 4), "bench_summary": report["summary"] if report else None}
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"\n=== 3D DONE in {train_s:.1f}s | {ckpt_path} ===", flush=True)


if __name__ == "__main__":
    main()
