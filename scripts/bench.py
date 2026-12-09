"""Frozen benchmark ("the ruler") for 3D mitosis-NCA checkpoints.

Reproduces the SHIPPED browser pipeline: encoder z -> per-mesh genome fine-tune (Adam on the
DNAField weights + z, 600 steps, on the 256 input points) -> grow from 1 seed cell for 90 steps
with the
checkpoint's physics constants (sigma, repel_r, chemotaxis), max_births=12, every cell updates
each tick.

Scoring is against a DENSE reference (>= 4096 points) of each test shape, not against the 256 input
points. A noise floor (256 points drawn from the dense reference) gives a perfect model's score.

Usage: .venv/bin/python scripts/bench.py --ckpt runs/v4_ptsG/model.pt --out runs/bench/v4_ptsG.json

Reusable API (see run_shape): grow with a custom field / z override for ablations.
"""

from __future__ import annotations

import contextlib
import copy
import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
import tyro

from mitosis_nca.model import (
    DNAField,
    MitosisNCA,
    PointCloudField,
    ShapeEncoder,
    adaptive_repel_r,
    dna_field_loss,
    weighted_chamfer_loss,
)
from mitosis_nca.shapes3d import (
    _fps_3d,
    sample_procedural_3d_shape,
    starfish3d_inside,
    torus_inside,
)

ROOT_DIR = Path(__file__).resolve().parent.parent

BENCH_VERSION = "v1"
DENSE_N = 8192
"""Dense reference size per test shape (>= 4096 required)."""
TEST_SEED_BASE = 777_000
"""Test shapes use seeds TEST_SEED_BASE + i; train_3d asserts its seeds avoid TEST_SEED_RANGE."""
TEST_SEED_RANGE = range(TEST_SEED_BASE, TEST_SEED_BASE + 1000)
SHAPE_NAMES = [
    "bunny",
    "teapot",
    "starfish3d",
    "torus",  # held-out in the README
    "helix",
    "trefoil",
    "mug",
    "letterE",
    "twoblobs",
    "plate_hole",  # out-of-family
]
OUT_OF_FAMILY = SHAPE_NAMES[4:]
N_INPUT = 256
AMPUTATE_KEEP_Q = 0.65
"""README amputation: remove living cells whose x is above this quantile of x (35% of cells)."""
REGROW_STEPS = 36


# ---------------------------------------------------------------------------------------------
# Test set (frozen, deterministic)
# ---------------------------------------------------------------------------------------------
def _curve_tube(curve: np.ndarray, radius: float):
    cv = torch.from_numpy(curve.astype(np.float32))

    def inside(x: np.ndarray, y: np.ndarray, z: np.ndarray) -> np.ndarray:
        q = torch.from_numpy(np.stack([x, y, z], axis=-1).astype(np.float32))
        out = [torch.cdist(c, cv).min(dim=1).values < radius for c in q.split(16384)]
        return torch.cat(out).numpy()

    return inside


def _helix_inside():
    t = np.linspace(
        0, 2.5 * 2 * np.pi, 1500
    )  # same coil as web makeHelix3D (r .5, 2.5 turns, tube .12)
    curve = np.stack([0.5 * np.cos(t), -0.7 + 1.4 * t / t.max(), 0.5 * np.sin(t)], axis=1)
    return _curve_tube(curve, 0.12)


def _trefoil_inside():
    t = np.linspace(0, 2 * np.pi, 1500)
    s = 0.27
    curve = s * np.stack(
        [np.sin(t) + 2 * np.sin(2 * t), np.cos(t) - 2 * np.cos(2 * t), -np.sin(3 * t)], 1
    )
    return _curve_tube(curve, 0.10)


def _mug_inside(x, y, z):
    r = np.hypot(x, y)
    body = (
        (r < 0.45) & (np.abs(z) < 0.45) & ~((r < 0.33) & (z > -0.33))
    )  # cup with 0.12 wall + floor
    ring = np.hypot(np.hypot(x - 0.45, z) - 0.22, y) < 0.07
    return body | (ring & (x > 0.40))  # handle (half torus) outside the wall


def _letter_e_inside(x, y, z):
    plate = np.abs(z) < 0.08
    spine = (x > -0.5) & (x < -0.3) & (np.abs(y) < 0.8)
    top = (x > -0.5) & (x < 0.45) & (y > 0.62) & (y < 0.8)
    bot = (x > -0.5) & (x < 0.45) & (y < -0.62) & (y > -0.8)
    mid = (x > -0.5) & (x < 0.3) & (np.abs(y) < 0.09)
    return plate & (spine | top | bot | mid)


def _twoblobs_inside(x, y, z):
    return ((x + 0.5) ** 2 + (y - 0.1) ** 2 + z**2 < 0.32**2) | (
        (x - 0.55) ** 2 + (y + 0.1) ** 2 + (z - 0.1) ** 2 < 0.26**2
    )


def _plate_hole_inside(x, y, z):
    return (
        (np.abs(x) < 0.75) & (np.abs(y) < 0.6) & (np.abs(z) < 0.06) & ~(np.hypot(x - 0.1, y) < 0.25)
    )


_SDF_SHAPES = {
    "starfish3d": lambda: starfish3d_inside,
    "torus": lambda: torus_inside,
    "helix": _helix_inside,
    "trefoil": _trefoil_inside,
    "mug": lambda: _mug_inside,
    "letterE": lambda: _letter_e_inside,
    "twoblobs": lambda: _twoblobs_inside,
    "plate_hole": lambda: _plate_hole_inside,
}


def _uniform_inside(inside, n: int, rng: np.random.Generator, bound: float = 0.95) -> np.ndarray:
    out: list[np.ndarray] = []
    got = 0
    for _ in range(400):
        c = rng.uniform(-bound, bound, size=(65536, 3)).astype(np.float32)
        hit = c[inside(c[:, 0], c[:, 1], c[:, 2])]
        out.append(hit)
        got += len(hit)
        if got >= n:
            return np.concatenate(out)[:n]
    raise RuntimeError("shape too thin for rejection sampling")


def _densify_surface(raw: np.ndarray, n: int, rng: np.random.Generator, k: int = 5) -> np.ndarray:
    """.bin meshes only hold 640 surface points: fill local triangles (point + 2 of its 5 NNs)."""
    pts = torch.from_numpy(raw)
    d = torch.cdist(pts, pts)
    d.fill_diagonal_(float("inf"))
    nn = d.topk(k, largest=False).indices.numpy()
    base = rng.integers(0, len(raw), size=n)
    a = nn[base, rng.integers(0, k, size=n)]
    b = nn[base, rng.integers(0, k, size=n)]
    w = rng.dirichlet(np.ones(3), size=n).astype(np.float32)
    dense = w[:, :1] * raw[base] + w[:, 1:2] * raw[a] + w[:, 2:] * raw[b]
    return np.concatenate([raw, dense])[:n].astype(np.float32)


def _normalise(inp: np.ndarray, ref: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Browser normalizePoints: centre on the mean of the 256 input points, max radius 0.85."""
    c = inp.mean(axis=0, keepdims=True)
    s = 0.85 / (np.linalg.norm(inp - c, axis=1).max() + 1e-6)
    return ((inp - c) * s).astype(np.float32), ((ref - c) * s).astype(np.float32)


@dataclass
class TestShape:
    name: str
    inp: np.ndarray
    """(256, 3) encoder / fit input, exactly what the browser builds."""
    ref: np.ndarray
    """(DENSE_N, 3) dense reference in the same frame."""
    spacing: float
    """Mean nearest-neighbour distance inside ref."""

    @property
    def thr(self) -> float:
        """Outside threshold: 2x the mean reference spacing."""
        return 2.0 * self.spacing


def mean_nn_spacing(ref: np.ndarray) -> float:
    t = torch.from_numpy(ref)
    res = []
    for c in t.split(1024):
        d = torch.cdist(c, t)
        d[torch.arange(len(c)), torch.arange(len(c)) + (len(res) * 1024)] = float("inf")
        res.append(d.min(dim=1).values)
    return float(torch.cat(res).mean())


def build_test_shape(name: str, shapes_dir: Path = ROOT_DIR / "assets/shapes") -> TestShape:
    """Frozen test shape. SDF shapes: input = 256 iid uniform points inside the volume (browser
    sampleProcedural, whose FPS is the identity at exactly 256 points); reference =
    8192 independent volume samples. bunny/teapot: input = browser FPS-256 of the 640 stored surface
    points; reference = those 640 points densified to 8192 by local-triangle interpolation (surface
    only; the .bin files contain nothing denser)."""
    seed = TEST_SEED_BASE + SHAPE_NAMES.index(name)
    rng = np.random.default_rng(seed)
    if name in ("bunny", "teapot"):
        raw = np.fromfile(shapes_dir / f"{name}.bin", dtype="<f4").reshape(-1, 3)
        inp = _fps_3d(raw, N_INPUT).astype(np.float32)
        ref = _densify_surface(raw, DENSE_N, rng)
    else:
        inside = _SDF_SHAPES[name]()
        inp = _uniform_inside(inside, N_INPUT, rng)
        ref = _uniform_inside(inside, DENSE_N, rng)
    inp, ref = _normalise(inp, ref)
    return TestShape(name, inp, ref, mean_nn_spacing(ref))


def build_test_set(names: list[str] | None = None) -> dict[str, TestShape]:
    return {n: build_test_shape(n) for n in (names or SHAPE_NAMES)}


# ---------------------------------------------------------------------------------------------
# Checkpoint loading, genome fit, RNG hygiene
# ---------------------------------------------------------------------------------------------
@dataclass
class Models:
    enc: ShapeEncoder
    dfd: DNAField
    nca: MitosisNCA
    meta: dict
    mean_z: torch.Tensor | None = None
    """Cached mean encoder z over the training pool (see train_pool_mean_z)."""


def load_models(ckpt: Path, device: torch.device) -> Models:
    """Load a checkpoint with ALL its physics constants (sigma_near/far, repel_r, chemotaxis)."""
    raw = torch.load(ckpt, map_location="cpu", weights_only=False)
    m = raw.get("config", {})

    def g(k, d):
        return type(d)(m[k]) if m.get(k) is not None else d

    dd = g("dna_dim", 48)
    enc = ShapeEncoder(3, dd)
    dfd = DNAField(3, dd, hidden=g("dna_hidden", 64))
    nca = MitosisNCA(
        3,
        g("channels", 16),
        dd,
        g("hidden", 128),
        sigma_near=g("sigma_near", 0.22),
        sigma_far=g("sigma_far", 0.52),
        repel_r=g("repel_r", 0.14),
        chemotaxis=g("chemotaxis", 0.0),
        death_p=g("death_p", 0.0),
        death_k=g("death_k", 6),
        death_logit=bool(m.get("death_logit", False)),
    )
    enc.load_state_dict(raw["encoder"])
    dfd.load_state_dict(raw["dna_field"])
    nca.load_state_dict(raw["nca"])  # strict: a death_logit checkpoint carries death_head
    for x in (enc, dfd, nca):
        x.to(device).eval()
    for k in ("lr_chemo", "fill_attract", "fill_rho", "fill_k", "fill_gate"):  # opt-in long-range terms (default off)
        if m.get(k) is not None:
            setattr(nca, k, float(m[k]))
    if m.get("fill_k") is not None:
        nca.fill_k = int(m["fill_k"])
    keys = ("sigma_near", "sigma_far", "repel_r", "chemotaxis", "death_p", "death_k", "death_logit")
    meta = {k: m.get(k) for k in keys}
    meta["max_cells"] = int(m.get("max_cells") or N_INPUT)
    meta["length_scale"] = m.get("length_scale")  # None -> derived from max_cells
    return Models(enc, dfd, nca, meta)


def fit_genome(dfd: DNAField, z0: torch.Tensor, tgt: torch.Tensor, steps: int):
    """Browser genome fine-tune: Adam on DNAField (lr 3e-3) + z (lr 0.02), 768 negatives/step."""
    f = copy.deepcopy(dfd)
    z = z0.detach().clone().requires_grad_(True)
    opt = torch.optim.Adam([{"params": f.parameters(), "lr": 3e-3}, {"params": [z], "lr": 0.02}])
    with torch.enable_grad():
        for _ in range(steps):
            loss = dna_field_loss(f, z, tgt, n_neg=768)
            opt.zero_grad()
            loss.backward()
            opt.step()
            with torch.no_grad():
                z.clamp_(-1, 1)  # browser clamps every step
    return f.eval(), z.detach()


def train_pool_mean_z(models: Models, pool_size: int = 512, surface_frac: float = 0.25):
    """Mean encoder z over a training-like pool: pool_size procedural shapes (rng seed 42, as
    train_3d's default), surface_frac of them shellified (v4_ptsG: 0.25), 256 points each.
    No rotation augmentation. Cached on models.mean_z. Returns (1, Z)."""
    if models.mean_z is None:
        rng = np.random.default_rng(42)
        shapes = []
        for _ in range(pool_size):
            if rng.random() < surface_frac:
                dense = sample_procedural_3d_shape(1024, rng)
                d2 = ((dense[:, None] - dense[None]) ** 2).sum(-1)
                np.fill_diagonal(d2, np.inf)
                knn = np.argpartition(d2, 8, axis=1)[:, :8]
                asym = np.linalg.norm(dense[knn].mean(axis=1) - dense, axis=1)
                keep = np.argsort(-asym)[: 2 * N_INPUT]
                shapes.append(_fps_3d(dense[keep], N_INPUT).astype(np.float32))
            else:
                shapes.append(sample_procedural_3d_shape(N_INPUT, rng).astype(np.float32))
        dev = next(models.nca.parameters()).device
        with torch.no_grad():
            z = models.enc(torch.from_numpy(np.stack(shapes)).to(dev))
        models.mean_z = z.mean(dim=0, keepdim=True)
    return models.mean_z


@contextlib.contextmanager
def preserve_rng():
    """Restore torch (cpu/mps/cuda) and numpy global RNG state on exit."""
    cpu = torch.get_rng_state()
    cuda = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
    mps = torch.mps.get_rng_state() if torch.backends.mps.is_available() else None
    try:
        yield
    finally:
        torch.set_rng_state(cpu)
        if cuda is not None:
            torch.cuda.set_rng_state_all(cuda)
        if mps is not None:
            torch.mps.set_rng_state(mps)


# ---------------------------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------------------------
def cloud_metrics(cells: torch.Tensor, ref: torch.Tensor, thr: float) -> dict[str, float]:
    """cells (n,3), ref (M,3). chamfer = mean of the two directional mean-NN distances."""
    d = torch.cdist(cells, ref)
    c2r = d.min(dim=1).values  # accuracy: every cell should sit on the shape
    r2c = d.min(dim=0).values  # coverage: every part of the shape should have a cell
    return {
        "chamfer": float(0.5 * (c2r.mean() + r2c.mean())),
        "c2r": float(c2r.mean()),
        "r2c": float(r2c.mean()),
        "outside": float((c2r > thr).float().mean()),
    }


def _legacy(pos, alive, mass, inp) -> float:
    return float(weighted_chamfer_loss(pos, alive, mass, inp)[0])


@torch.no_grad()
def grow(
    nca: MitosisNCA,
    field,
    z: torch.Tensor,
    steps: int,
    state=None,
    max_births: int = 12,
    fire_rate: float = 1.0,
    max_cells: int = N_INPUT,
):
    """Roll the NCA. state=None starts from the single seed cell. Returns (pos, h, alive, mass)."""
    if state is None:
        state = nca.init_embryo(1, max_cells, z.device)
    pos, h, alive, mass, _ = nca.rollout(
        *state, z, field, steps=steps, max_births=max_births, fire_rate=fire_rate
    )
    return pos, h, alive, mass


def amputate_x(state, q: float = AMPUTATE_KEEP_Q):
    """README amputation: kill living cells whose x exceeds the q-quantile of live x."""
    pos, h, alive, mass = (t.clone() for t in state)
    live = torch.nonzero(alive[0] > 0.5).squeeze(-1)
    cut = live[pos[0, live, 0] > torch.quantile(pos[0, live, 0], q)]
    alive[0, cut] = 0.0
    mass[0, cut] = 0.0
    h[0, cut] = 0.0
    pos[0, cut] = 0.0
    return pos, h, alive, mass


class RandomDivMLP(torch.nn.Module):
    """Replaces the NCA's cell_mlp for the no-learned-NCA baseline (ablation B1).

    dh = 0, dpos = 0 (raw 0 -> tanh 0), bud_dh = 0; division random: before every step the caller
    sets .alive and .k, and exactly k random living cells get div_logit +10 (all others -10) with
    random bud directions. Steric repulsion, chemotaxis, soft wall and the step's own bookkeeping
    are untouched."""

    def __init__(self, channels: int, dim: int) -> None:
        super().__init__()
        self.c, self.dim = channels, dim
        self.alive: torch.Tensor | None = None
        self.k = 0

    def forward(self, percept: torch.Tensor) -> torch.Tensor:
        bsz, n, _ = percept.shape
        raw = percept.new_zeros(bsz, n, 2 * self.c + 2 * self.dim + 1)
        i = self.c + self.dim
        raw[..., i] = -10.0
        raw[..., i + 1 : i + 1 + self.dim] = torch.randn(bsz, n, self.dim, device=percept.device)
        live = torch.nonzero(self.alive[0] > 0.5).squeeze(-1)
        k = min(self.k, live.numel())
        if k > 0:
            raw[0, live[torch.randperm(live.numel(), device=live.device)[:k]], i] = 10.0
        return raw


class BoundField(torch.nn.Module):
    """Ignores the dna argument and always uses its own z (lets the NCA see a different z)."""

    def __init__(self, field, z: torch.Tensor) -> None:
        super().__init__()
        self.field, self.z = field, z

    def forward(self, coords: torch.Tensor, dna: torch.Tensor) -> torch.Tensor:
        return self.field(coords, self.z.expand(coords.shape[0], -1))


@torch.no_grad()
def grow_loop(
    nca: MitosisNCA,
    field,
    z: torch.Tensor,
    steps: int,
    state,
    max_births: int,
    fire_rate: float = 1.0,
    births: list[int] | None = None,
    record: list[int] | None = None,
):
    """Step-by-step grow (same as grow()). record: append per-step birth counts. births: per-step
    birth schedule for a RandomDivMLP nca (nca.cell_mlp)."""
    pos, h, alive, mass = state
    for t in range(steps):
        if births is not None:
            nca.cell_mlp.alive, nca.cell_mlp.k = alive, births[t]
        pos, h, alive, mass, nb = nca.step(
            pos, h, alive, mass, z, field, max_births=max_births, fire_rate=fire_rate
        )
        if record is not None:
            record.append(nb)
    return pos, h, alive, mass


@torch.no_grad()
def max_field_point(field, z: torch.Tensor, n: int = 33, bound: float = 1.0) -> torch.Tensor:
    """Grid point of highest fitted-field logit, (3,)."""
    g = torch.linspace(-bound, bound, n, device=z.device)
    grid = torch.stack(torch.meshgrid(g, g, g, indexing="ij"), dim=-1).reshape(1, -1, 3)
    return grid[0, field(grid, z).argmax()]


@dataclass
class RunOpts:
    steps: int = 90
    fit_steps: int = 600
    regrow_steps: int = REGROW_STEPS
    max_births: int | None = None
    """Births per tick. None -> 12 * max_cells / 256 (12 at 256, the browser value)."""
    max_cells: int | None = None
    """Cell pool / noise-floor size N. None -> the checkpoint's max_cells (256 for v4 ckpts)."""
    length_scale: float | None = None
    """None -> checkpoint's, else (256 / N)^(1/3). Multiplies all physics lengths (see model.py)."""
    sigma_near: float | None = None
    sigma_far: float | None = None
    repel_r: float | None = None
    """Override the checkpoint's BASE constants (still multiplied by length_scale)."""
    fire_rate: float = 1.0
    z_noise: float = 0.0
    """Std of noise added to the encoder z before the fit (browser: 0)."""
    field_mode: str = "fit"
    """'fit' = browser pipeline; 'frozen' = un-fitted DNAField; 'points' = PointCloudField on the
    256 input points (no fit; shippable); 'oracle' = PointCloudField on the dense reference
    (upper bound, NOT shippable)."""
    pc_radius: float = 0.095
    pc_width: float = 0.05
    """PointCloudField radius / width (the training values are the defaults)."""
    nca_mode: str = "learned"
    """'learned' = the checkpoint's NCA; 'physics' = RandomDivMLP baseline (ablation B1)."""
    nca_z: str = "fit"
    """z the NCA sees: 'fit' (fitted z, default), 'zero', or 'mean' (mean training-pool encoder z).
    The field always uses the fitted z (ablation B2)."""
    z_init: str = "enc"
    """Start of the genome fit: 'enc' = encoder z (default) or 'mean' = mean pool z (B3)."""
    lr_chemo: float | None = None
    """Override MitosisNCA.lr_chemo (None = checkpoint's, default 0)."""
    fill_attract: float | None = None
    """Override MitosisNCA.fill_attract (attraction to under-filled tissue; None = checkpoint's)."""
    fill_rho: float | None = None
    """Override MitosisNCA.fill_rho (cell density that counts as filled)."""
    fill_k: int | None = None
    """Override MitosisNCA.fill_k (random probe points per step)."""
    fill_gate: float | None = None
    """Override MitosisNCA.fill_gate (1 = scale the pull by 1 - own field occupancy)."""
    death_p: float | None = None
    """Override MitosisNCA.death_p (apoptosis occupancy threshold; None = checkpoint's, 0 = off)."""
    death_k: int | None = None
    """Override MitosisNCA.death_k (consecutive low-occupancy steps before death)."""
    seed_mode: str = "origin"
    """'origin' (default), 'centroid' (input point nearest the input centroid), 'maxfield'
    (grid point of max fitted-field logit) (B4)."""
    adapt_c: float | None = None
    """C9a adaptive spacing: repel_r = adapt_c * mean NN distance of the 256 input points, clamped
    to [adapt_lo, adapt_hi] (None = off, fixed checkpoint repel_r)."""
    adapt_lo: float = 0.06
    adapt_hi: float = 0.14
    adapt_fill: bool = False
    """Also scale fill_sigma by the adapted repel_r / checkpoint repel_r."""


def resolve_physics(models: Models, opts: RunOpts) -> tuple[MitosisNCA, int, int, float]:
    """(nca copy with scaled physics, N cells, births per tick, length scale). 256 -> unchanged."""
    n = opts.max_cells or models.meta.get("max_cells") or N_INPUT
    ck_n = models.meta.get("max_cells") or N_INPUT
    ck_s = models.meta.get("length_scale") if n == ck_n else None
    s = opts.length_scale or ck_s or (N_INPUT / n) ** (1 / 3)
    births = opts.max_births or max(1, round(12 * n / N_INPUT))
    nca = copy.deepcopy(models.nca)
    nca.length_scale = float(s)
    for k in ("sigma_near", "sigma_far", "repel_r"):
        if getattr(opts, k) is not None:
            setattr(nca, k, getattr(opts, k))
    return nca, int(n), int(births), float(s)


def run_shape(
    models: Models,
    shape: TestShape,
    seed: int,
    opts: RunOpts,
    *,
    field=None,
    z: torch.Tensor | None = None,
    return_cells: bool = False,
) -> dict:
    """One shape, one seed: encode -> fit -> grow -> score -> amputate -> regrow -> score.

    field: skip the fit and use this field (custom/ablated); z: override the DNA fed to the
    NCA (and used as the fit's starting point). Everything else follows opts.
    """
    dev = next(models.nca.parameters()).device
    torch.manual_seed(1000 + seed)
    inp = torch.from_numpy(shape.inp).unsqueeze(0).to(dev)
    ref = torch.from_numpy(shape.ref).to(dev)
    with torch.no_grad():
        z0 = models.enc(inp) if z is None else z.to(dev)
        if opts.z_init == "mean":
            z0 = train_pool_mean_z(models).to(dev)
        if opts.z_noise > 0:
            z0 = (z0 + opts.z_noise * torch.randn_like(z0)).clamp(-1, 1)
    if field is not None:
        fld, zf = field, z0
    elif opts.field_mode == "fit":
        fld, zf = fit_genome(models.dfd, z0, inp, opts.fit_steps)
    elif opts.field_mode == "points":
        fld, zf = PointCloudField(inp, opts.pc_radius, opts.pc_width), z0
    elif opts.field_mode == "oracle":
        fld, zf = PointCloudField(ref.unsqueeze(0), opts.pc_radius, opts.pc_width), z0
    else:
        fld, zf = models.dfd, z0
    nca, n_cells, max_births, _ = resolve_physics(models, opts)
    fz, ffld = zf, fld
    for k in ("lr_chemo", "fill_attract", "fill_rho", "fill_k", "fill_gate", "death_p", "death_k"):
        if getattr(opts, k) is not None:
            setattr(nca, k, getattr(opts, k))
    if opts.nca_z != "fit":
        fz = torch.zeros_like(zf) if opts.nca_z == "zero" else train_pool_mean_z(models).to(dev)
        ffld = BoundField(fld, zf)
    if opts.adapt_c is not None:
        base_r = nca.repel_r
        nca.repel_r = adaptive_repel_r(inp[0], opts.adapt_c, opts.adapt_lo, opts.adapt_hi)
        if opts.adapt_fill:
            nca.fill_sigma = nca.fill_sigma * nca.repel_r / base_r
    seed_pos = None
    if opts.seed_mode == "centroid":
        c = inp[0].mean(dim=0, keepdim=True)
        seed_pos = inp[0][torch.cdist(c, inp[0]).argmin()]
    elif opts.seed_mode == "maxfield":
        seed_pos = max_field_point(fld, zf)
    if seed_pos is not None:
        out_seed = [round(float(v), 3) for v in seed_pos]
    state0 = nca.init_embryo(1, n_cells, dev, seed_pos=seed_pos)
    sched1: list[int] = []
    sched2: list[int] = []
    if opts.nca_mode == "physics":
        # Record the learned NCA's per-step births on this field, then replay them randomly.
        st = grow_loop(
            nca, ffld, fz, opts.steps, state0, max_births, opts.fire_rate, record=sched1
        )
        grow_loop(
            nca, ffld, fz, opts.regrow_steps, amputate_x(st), max_births, opts.fire_rate,
            record=sched2,
        )
        nca = copy.deepcopy(nca)
        nca.cell_mlp = RandomDivMLP(nca.channels, nca.dim)
        state = grow_loop(
            nca, ffld, fz, opts.steps, state0, max_births, opts.fire_rate, births=sched1
        )
    else:
        state = grow_loop(nca, ffld, fz, opts.steps, state0, max_births, opts.fire_rate)
    pos, _, alive, mass = state
    live = alive[0] > 0.5
    out = cloud_metrics(pos[0][live], ref, shape.thr)
    out["legacy"] = _legacy(pos, alive, mass, inp)
    out["n_cells"] = int(live.sum())
    out["repel_r"] = nca.repel_r
    cut = amputate_x(state)
    out["n_after_cut"] = int((cut[2][0] > 0.5).sum())
    rg = grow_loop(
        nca, ffld, fz, opts.regrow_steps, cut, max_births, opts.fire_rate,
        births=sched2 if opts.nca_mode == "physics" else None,
    )
    rlive = rg[2][0] > 0.5
    if seed_pos is not None:
        out["seed"] = out_seed
    out["regrow_chamfer"] = cloud_metrics(rg[0][0][rlive], ref, shape.thr)["chamfer"]
    out["n_regrown"] = int(rlive.sum())
    if return_cells:
        out["cells"] = pos[0][live].cpu().numpy()
        out["regrown_cells"] = rg[0][0][rlive].cpu().numpy()
    return out


def noise_floor(shape: TestShape, draws: int = 10, n: int = N_INPUT) -> dict[str, float]:
    """A perfect model's score: n (default 256) points drawn from the dense reference.

    iid draw (the spec) and farthest-point draw (what a well-spread 256-cell model could reach).
    The drawn points are removed from the reference first so they do not match themselves.
    regrow_chamfer for a perfect model equals chamfer."""
    rng = np.random.default_rng(TEST_SEED_BASE + 500)
    ref = torch.from_numpy(shape.ref)
    inp = torch.from_numpy(shape.inp).unsqueeze(0)
    acc: dict[str, list[float]] = {}
    for kind in ("iid", "fps"):
        for _ in range(draws):
            if kind == "iid":
                idx = rng.choice(len(ref), n, replace=False)
            else:
                n_sub = min(len(ref), max(2048, 4 * n))
                sub = rng.choice(len(ref), n_sub, replace=False)
                first = _fps_3d(shape.ref[sub][rng.permutation(n_sub)], n)
                idx = sub[torch.cdist(torch.from_numpy(first), ref[sub]).argmin(dim=1).numpy()]
            keep = np.ones(len(ref), bool)
            keep[idx] = False
            cells = ref[idx]
            m = cloud_metrics(cells, ref[keep], shape.thr)
            ones = torch.ones(1, n)
            m["legacy"] = _legacy(cells.unsqueeze(0), ones, ones, inp)
            suffix = "" if kind == "iid" else "_fps"
            for k, v in m.items():
                acc.setdefault(k + suffix, []).append(v)
    return {k: float(np.mean(v)) for k, v in acc.items()}


# ---------------------------------------------------------------------------------------------
# Full benchmark
# ---------------------------------------------------------------------------------------------
METRICS = ["chamfer", "c2r", "r2c", "legacy", "outside", "regrow_chamfer"]


def run_bench(
    models: Models,
    seeds: int = 3,
    opts: RunOpts | None = None,
    names: list[str] | None = None,
    verbose: bool = True,
) -> dict:
    """Run the whole test set. RNG state of the caller is preserved. Returns a JSON-able dict."""
    opts = opts or RunOpts()
    t0 = time.perf_counter()
    _, n_cells, max_births, scale = resolve_physics(models, opts)
    res: dict = {
        "bench_version": BENCH_VERSION, "opts": asdict(opts), "seeds": seeds, "shapes": {},
        "resolved": {"max_cells": n_cells, "max_births": max_births, "length_scale": scale},
    }
    with preserve_rng():
        for name, shape in build_test_set(names).items():
            runs = [run_shape(models, shape, s, opts) for s in range(seeds)]
            entry = {
                "floor": noise_floor(shape, n=n_cells),
                "spacing": shape.spacing,
                "thr": shape.thr,
                "runs": runs,
            }
            for k in METRICS + ["n_cells", "n_regrown"]:
                v = np.array([r[k] for r in runs], dtype=float)
                entry[k] = {"mean": float(v.mean()), "std": float(v.std())}
            entry["norm_chamfer"] = entry["chamfer"]["mean"] / entry["floor"]["chamfer"]
            res["shapes"][name] = entry
            if verbose:
                print(
                    f"  {name:11s} chamfer {entry['chamfer']['mean']:.4f}"
                    f"+-{entry['chamfer']['std']:.4f}"
                    f" floor {entry['floor']['chamfer']:.4f} x{entry['norm_chamfer']:.2f}"
                    f" out {entry['outside']['mean']:.3f}",
                    flush=True,
                )
    res["summary"] = summarise(res)
    res["seconds"] = round(time.perf_counter() - t0, 1)
    return res


def summarise(res: dict) -> dict:
    """Mean across shapes (all / README four / out-of-family) of mean-over-seeds metrics."""
    groups = {
        "all": list(res["shapes"]),
        "readme4": [n for n in SHAPE_NAMES[:4] if n in res["shapes"]],
        "ood": [n for n in OUT_OF_FAMILY if n in res["shapes"]],
    }
    out = {}
    for g, ns in groups.items():
        if not ns:
            continue
        s = res["shapes"]
        row = {k: float(np.mean([s[n][k]["mean"] for n in ns])) for k in METRICS}
        row["floor_chamfer"] = float(np.mean([s[n]["floor"]["chamfer"] for n in ns]))
        row["floor_legacy"] = float(np.mean([s[n]["floor"]["legacy"] for n in ns]))
        row["floor_outside"] = float(np.mean([s[n]["floor"]["outside"] for n in ns]))
        row["norm_chamfer"] = float(np.mean([s[n]["norm_chamfer"] for n in ns]))
        out[g] = row
    return out


def format_table(res: dict) -> str:
    """Markdown table: per shape chamfer +- std, floor (iid / fps), normalised, other metrics."""
    n = res["seeds"]
    rows = [
        f"| shape | chamfer (mean±std, {n} seeds) | floor iid | floor fps | chamfer/floor "
        "| c2r | r2c "
        "| legacy (floor) | outside (floor) | regrow chamfer |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for name, e in res["shapes"].items():
        f = e["floor"]
        rows.append(
            f"| {name} | {e['chamfer']['mean']:.4f} ± {e['chamfer']['std']:.4f} "
            f"| {f['chamfer']:.4f} "
            f"| {f['chamfer_fps']:.4f} | {e['norm_chamfer']:.2f} | {e['c2r']['mean']:.4f} "
            f"| {e['r2c']['mean']:.4f} | {e['legacy']['mean']:.4f} ({f['legacy']:.4f}) "
            f"| {e['outside']['mean']:.3f} ({f['outside']:.3f}) "
            f"| {e['regrow_chamfer']['mean']:.4f} ± {e['regrow_chamfer']['std']:.4f} |"
        )
    for g, s in res["summary"].items():
        rows.append(
            f"| **mean {g}** | {s['chamfer']:.4f} | {s['floor_chamfer']:.4f} | "
            f"| {s['norm_chamfer']:.2f} "
            f"| {s['c2r']:.4f} | {s['r2c']:.4f} | {s['legacy']:.4f} ({s['floor_legacy']:.4f}) "
            f"| {s['outside']:.3f} ({s['floor_outside']:.3f}) | {s['regrow_chamfer']:.4f} |"
        )
    return "\n".join(rows)


def pick_device() -> torch.device:
    return torch.device(
        "cuda"
        if torch.cuda.is_available()
        else "mps"
        if torch.backends.mps.is_available()
        else "cpu"
    )


@dataclass
class BenchConfig:
    ckpt: Path = ROOT_DIR / "runs/v4_ptsG/model.pt"
    seeds: int = 3
    """Seeds vary the fit (query sampling, optional z_noise); rollout is deterministic at fire 1."""
    fit_steps: int = 600
    steps: int = 90
    z_noise: float = 0.0
    nca_mode: str = "learned"
    """'learned' or 'physics' (B1: zero dpos/dh, random division at the learned birth schedule)."""
    nca_z: str = "fit"
    """z fed to the NCA: 'fit' (default), 'zero' (B2) or 'mean' (B2b)."""
    z_init: str = "enc"
    """Genome-fit start: 'enc' (default) or 'mean' pool z (B3)."""
    field_mode: str = "fit"
    """'fit' (browser pipeline), 'points' (PointCloudField from the 256 input points, no fit),
    'oracle' (PointCloudField from the dense reference; upper bound only), 'frozen'."""
    pc_radius: float = 0.095
    pc_width: float = 0.05
    seed_mode: str = "origin"
    """Seed position: 'origin' (default), 'centroid', 'maxfield' (B4)."""
    adapt_c: float | None = None
    """C9a adaptive spacing: repel_r = adapt_c * mean NN dist of the input points (None = off)."""
    adapt_lo: float = 0.06
    adapt_hi: float = 0.14
    """Clamp range of the adapted repel_r."""
    adapt_fill: bool = False
    """Also scale fill_sigma by adapted repel_r / checkpoint repel_r."""
    lr_chemo: float | None = None
    """Multi-scale chemotaxis strength (radii 0.3, 0.6); None = checkpoint's (default 0 = off)."""
    fill_attract: float | None = None
    """Attraction to under-filled tissue strength; None = checkpoint's (default 0 = off)."""
    fill_rho: float | None = None
    """Cell density counted as filled for fill_attract (model default 3.0)."""
    fill_k: int | None = None
    """Random probe points per step for fill_attract (model default 32)."""
    fill_gate: float | None = None
    """1 = scale the fill pull by (1 - own field occupancy) (model default 0)."""
    death_p: float | None = None
    """Apoptosis occupancy threshold override (model default 0 = off)."""
    death_k: int | None = None
    """Apoptosis consecutive-low-steps override (model default 6)."""
    shapes: list[str] | None = None
    """Subset of shapes (default all 10)."""
    max_cells: int | None = None
    """Cells N to grow and noise-floor size (default: the checkpoint's, 256 for v4/v5-C1 ckpts)."""
    length_scale: float | None = None
    """Physics length scale (default (256/N)^(1/3); the checkpoint's wins when N matches it)."""
    max_births: int | None = None
    """Births per tick (default 12 * N / 256)."""
    sigma_near: float | None = None
    sigma_far: float | None = None
    repel_r: float | None = None
    """Base-constant overrides (still multiplied by length_scale)."""
    regrow_steps: int = REGROW_STEPS
    out: Path | None = None
    """JSON output path (default runs/bench/<ckpt dir name>.json)."""


def main() -> None:
    cfg = tyro.cli(BenchConfig)
    dev = pick_device()
    models = load_models(cfg.ckpt, dev)
    opts = RunOpts(
        steps=cfg.steps,
        fit_steps=cfg.fit_steps,
        z_noise=cfg.z_noise,
        nca_mode=cfg.nca_mode,
        nca_z=cfg.nca_z,
        z_init=cfg.z_init,
        field_mode=cfg.field_mode,
        pc_radius=cfg.pc_radius,
        pc_width=cfg.pc_width,
        seed_mode=cfg.seed_mode,
        adapt_c=cfg.adapt_c,
        adapt_lo=cfg.adapt_lo,
        adapt_hi=cfg.adapt_hi,
        adapt_fill=cfg.adapt_fill,
        lr_chemo=cfg.lr_chemo,
        fill_attract=cfg.fill_attract,
        fill_rho=cfg.fill_rho,
        fill_k=cfg.fill_k,
        fill_gate=cfg.fill_gate,
        death_p=cfg.death_p,
        death_k=cfg.death_k,
        max_cells=cfg.max_cells,
        length_scale=cfg.length_scale,
        max_births=cfg.max_births,
        sigma_near=cfg.sigma_near,
        sigma_far=cfg.sigma_far,
        repel_r=cfg.repel_r,
        regrow_steps=cfg.regrow_steps,
    )
    print(f"bench {BENCH_VERSION} ckpt={cfg.ckpt} device={dev} physics={models.meta}", flush=True)
    res = run_bench(models, cfg.seeds, opts, names=cfg.shapes)
    res["ckpt"] = str(cfg.ckpt)
    res["device"] = str(dev)
    out = cfg.out or ROOT_DIR / "runs/bench" / f"{cfg.ckpt.parent.name}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=1) + "\n")
    print(format_table(res))
    print(f"seconds={res['seconds']} saved {out}")


if __name__ == "__main__":
    main()
