from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.checkpoint


class ShapeEncoder(nn.Module):
    """Tiny PointNet mapping any target 2D/3D point cloud (B, M, D) -> bounded DNA vector (B, Z)."""

    def __init__(self, dim: int = 2, dna_dim: int = 32, hidden: int = 64) -> None:
        super().__init__()
        self.dim = dim
        self.dna_dim = dna_dim
        self.point_mlp = nn.Sequential(
            nn.Linear(dim, hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.SiLU(),
        )
        self.head = nn.Sequential(
            nn.Linear(hidden * 2, hidden),
            nn.SiLU(),
            nn.Linear(hidden, dna_dim),
        )

    def forward(self, pts: torch.Tensor) -> torch.Tensor:
        feat = self.point_mlp(pts)  # (B, M, H)
        pooled = torch.cat([feat.max(dim=1).values, feat.mean(dim=1)], dim=-1)
        return torch.tanh(self.head(pooled))


class DNAField(nn.Module):
    """Tiny implicit body-plan gene decoder: (local_hox_coord, dna) -> tissue occupancy logit.

    Trained directly alongside the PointNet ShapeEncoder so the 32-float DNA never collapses
    to an average blob, while staying 100% local (queried only at each cell's neighbor-reconciled
    Hox coordinate).
    """

    def __init__(self, dim: int = 2, dna_dim: int = 32, hidden: int = 64) -> None:
        super().__init__()
        self.dim = dim
        self.dna_dim = dna_dim
        self.net = nn.Sequential(
            nn.Linear(dim + dna_dim, hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.SiLU(),
            nn.Linear(hidden, 1),
        )

    def forward(self, coords: torch.Tensor, dna: torch.Tensor) -> torch.Tensor:
        """coords: (B, M, D), dna: (B, Z) -> logits (B, M)."""
        dna_exp = dna.unsqueeze(1).expand(coords.shape[0], coords.shape[1], self.dna_dim)
        return self.net(torch.cat([coords, dna_exp], dim=-1)).squeeze(-1)


class PointCloudField(nn.Module):
    """Occupancy straight from the target point cloud: logit = (radius - nearest-point distance) / width.

    Drop-in replacement for DNAField in MitosisNCA.step. The browser has the dropped mesh's points,
    so it can evaluate the same function exactly (no ES, no lossy 48-float bottleneck).
    """

    def __init__(self, points: torch.Tensor, radius: float = 0.095, width: float = 0.05) -> None:
        super().__init__()
        self.points = points  # (B, M, D)
        self.radius = radius
        self.width = width

    def forward(self, coords: torch.Tensor, dna: torch.Tensor) -> torch.Tensor:
        # Fixed environment signal: no backprop through nearest-point distances (sharp, unstable).
        with torch.no_grad():
            d = torch.cdist(coords, self.points).min(dim=-1).values
        return (self.radius - d) / self.width


def adaptive_repel_r(points: torch.Tensor, c: float, lo: float, hi: float) -> float:
    """Per-shape repulsion radius = c * mean nearest-neighbour distance of the input points, clamped.

    Thin / small shapes have small point spacing (the 256 points share a small volume), so they get a
    smaller radius; points is (M, D) or (1, M, D).
    """
    p = points.reshape(-1, points.shape[-1])
    d = torch.cdist(p, p)
    d.fill_diagonal_(float("inf"))
    return float(min(max(c * float(d.min(dim=1).values.mean()), lo), hi))


class MitosisNCA(nn.Module):
    """DNA-conditioned True Mitosis Neural Cellular Automaton in continuous 2D/3D space.

    - Starts from 1 living seed cell at the origin inside a pool of N slots.
    - 100% translation-invariant & permutation-invariant local perception:
      each cell sees [own h, neighbor mean h, directional chemical gradients, log(1+density), dna].
    - Outputs chemical update dh, active velocity dpos, division logit, budding direction,
      and asymmetric daughter state delta.
    """

    def __init__(
        self,
        dim: int = 2,
        channels: int = 16,
        dna_dim: int = 32,
        hidden: int = 128,
        sigma_near: float = 0.18,
        sigma_far: float = 0.45,
        repel_r: float = 0.105,
        chemotaxis: float = 0.0,
        lr_chemo: float = 0.0,
        lr_radii: tuple[float, ...] = (0.3, 0.6),
        fill_attract: float = 0.0,
        fill_k: int = 32,
        fill_rho: float = 3.0,
        fill_sigma: float = 0.12,
        fill_gate: float = 0.0,
        death_p: float = 0.0,
        death_k: int = 6,
        death_logit: bool = False,
        length_scale: float = 1.0,
    ) -> None:
        super().__init__()
        self.dim = dim
        self.channels = channels
        self.dna_dim = dna_dim
        self.sigma_near = sigma_near
        self.sigma_far = sigma_far
        self.repel_r = repel_r
        # Fixed physics prior: cells drift up the DNAField occupancy gradient (from the stencil),
        # so the grown shape follows the field that browser ES optimizes.
        self.chemotaxis = chemotaxis
        # Opt-in long-range attraction (default off; see docs/exp_v5_log.md C6):
        # (a) lr_chemo: multi-scale chemotaxis, same stencil as above at larger probe radii lr_radii
        #     (6 extra field evals per cell per radius);
        # (b) fill_attract: pull toward under-filled tissue. Each step fill_k uniform random points
        #     in [-1, 1]^D get weight relu(field occupancy - cell density / fill_rho); every cell
        #     drifts by fill_attract * mean_k(weight_k * unit direction to point k).
        self.lr_chemo = lr_chemo
        self.lr_radii = tuple(lr_radii)
        self.fill_attract = fill_attract
        self.fill_k = fill_k
        self.fill_rho = fill_rho
        self.fill_sigma = fill_sigma
        # fill_gate 1: scale the pull by (1 - own field occupancy), so cells inside tissue stay put
        self.fill_gate = fill_gate
        # Optional apoptosis (0 = off, old checkpoints unchanged): a cell dies when the field
        # occupancy at its own coordinate stays below death_p for death_k consecutive steps, or
        # (death_logit) when a learned death head fires (sigmoid > 0.5, straight-through on mass).
        self.death_p = death_p
        self.death_k = death_k
        self.death_logit = death_logit
        self.last_deaths: torch.Tensor | None = None
        self._low: torch.Tensor | None = None  # per-cell consecutive-low-occupancy counter
        # Cell-spacing scale (256 / N)^(1/3) for N-cell runs. Every physical length (kernels,
        # repulsion radius, probe offset, bud distance, step sizes) is multiplied by it, and the
        # network inputs that carry absolute length (Hox coords) are divided by it, so the MLP sees
        # the same numbers as at 256 cells. 1.0 reproduces the original dynamics exactly.
        self.length_scale = length_scale

        # [h, mean_near, mean_far, grad_near, grad_far, log1p(dens), local_coord, dna_stencil, dna]
        stencil_dim = 1 + 2 * dim
        in_dim = channels * (3 + 2 * dim) + 2 + dim + stencil_dim + dna_dim
        # Outputs: dh (C) + dpos (D) + div_logit (1) + div_dir (D) + bud_dh (C)
        out_dim = channels * 2 + dim * 2 + 1

        out_layer = nn.Linear(hidden, out_dim)
        nn.init.normal_(out_layer.weight, std=0.01)
        nn.init.zeros_(out_layer.bias)
        # Mild positive bias on div_logit so the initial 1 seed cell starts dividing immediately
        with torch.no_grad():
            out_layer.bias[channels + dim] = 0.6

        self.cell_mlp = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.SiLU(),
            out_layer,
        )
        if death_logit:
            self.death_head = nn.Linear(hidden, 1)
            nn.init.zeros_(self.death_head.weight)
            nn.init.constant_(self.death_head.bias, -2.0)

    def init_embryo(
        self,
        batch_size: int,
        max_cells: int,
        device: torch.device | str,
        seed_pos: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Initialize B single-cell seeds (default at origin): (pos, h, alive, mass).

        seed_pos: optional (D,) or (B, D) seed position. The Hox coord channels h[..., :dim] equal
        the position (the field frame), so both are set to it.
        """
        pos = torch.zeros((batch_size, max_cells, self.dim), dtype=torch.float32, device=device)
        h = torch.zeros((batch_size, max_cells, self.channels), dtype=torch.float32, device=device)
        alive = torch.zeros((batch_size, max_cells), dtype=torch.float32, device=device)
        mass = torch.zeros((batch_size, max_cells), dtype=torch.float32, device=device)

        # Slot 0 starts alive at origin (local Hox coord = 0) with seed marker in channel dim
        self._low = None
        alive[:, 0] = 1.0
        mass[:, 0] = 1.0
        h[:, 0, self.dim] = 1.0
        if seed_pos is not None:
            sp = torch.as_tensor(seed_pos, dtype=torch.float32, device=device).reshape(-1, self.dim)
            pos[:, 0] = sp
            h[:, 0, : self.dim] = sp
        return pos, h, alive, mass

    def _fill_pull(
        self,
        pos: torch.Tensor,
        local_coord: torch.Tensor,
        alive: torch.Tensor,
        dna: torch.Tensor,
        dna_field: DNAField,
    ) -> torch.Tensor:
        """Mean unit direction to random under-filled field points (B, N, D); see __init__."""
        bsz, _, dim = pos.shape
        pts = torch.empty((bsz, self.fill_k, dim), device=pos.device).uniform_(-1.0, 1.0)
        occ = torch.sigmoid(dna_field(pts, dna))  # (B, K)
        d = pts.unsqueeze(1) - pos.unsqueeze(2)  # (B, N, K, D), pos -> point
        d2 = (d * d).sum(dim=-1)  # (B, N, K)
        dens = (torch.exp(-d2 / (2.0 * (self.length_scale * self.fill_sigma) ** 2)) * alive.unsqueeze(-1)).sum(dim=1)
        weight = F.relu(occ - (dens / self.fill_rho).clamp(max=1.0))  # (B, K)
        unit = d / (d2.sqrt().unsqueeze(-1) + 1e-3)
        return (weight.unsqueeze(1).unsqueeze(-1) * unit).sum(dim=2) / self.fill_k

    def step(
        self,
        pos: torch.Tensor,
        h: torch.Tensor,
        alive: torch.Tensor,
        mass: torch.Tensor,
        dna: torch.Tensor,
        dna_field: DNAField,
        max_births: int = 8,
        fire_rate: float = 0.85,
        allow_mitosis: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, int]:
        bsz, n_slots, dim = pos.shape
        device = pos.device
        s = self.length_scale
        sigma_near, sigma_far, repel_r = s * self.sigma_near, s * self.sigma_far, s * self.repel_r

        # Pairwise displacement r[b, i, j] = pos[b, j] - pos[b, i]
        r = pos.unsqueeze(1) - pos.unsqueeze(2)  # (B, N, N, D)
        d2 = (r * r).sum(dim=-1)  # (B, N, N)
        dist = torch.sqrt(d2 + 1e-6)

        eye = torch.eye(n_slots, device=device, dtype=pos.dtype).unsqueeze(0)
        not_self = 1.0 - eye
        alive_j = alive.unsqueeze(1)  # (B, 1, N)

        # Two-scale morphogen perception (short-range local boundary + medium-range body plan)
        w_near = torch.exp(-d2 / (2.0 * sigma_near * sigma_near)) * alive_j * not_self
        w_far = torch.exp(-d2 / (2.0 * sigma_far * sigma_far)) * alive_j * not_self
        ws_near = w_near.sum(dim=-1, keepdim=True)
        ws_far = w_far.sum(dim=-1, keepdim=True)
        inv_near = 1.0 / (ws_near + 0.25)
        inv_far = 1.0 / (ws_far + 0.25)

        # Perceived chemistry: Hox-coordinate channels rescaled to the 256-cell length unit.
        h_p = h if s == 1.0 else torch.cat([h[..., :dim] / s, h[..., dim:]], dim=-1)
        mean_near = torch.bmm(w_near, h_p) * inv_near
        mean_far = torch.bmm(w_far, h_p) * inv_far
        dir_unit = r / (dist.unsqueeze(-1) + 1e-4)  # (B, N, N, D)

        grads: list[torch.Tensor] = []
        for axis in range(dim):
            grads.append(torch.bmm(w_near * dir_unit[..., axis], h_p) * inv_near)
        for axis in range(dim):
            grads.append(torch.bmm(w_far * dir_unit[..., axis], h_p) * inv_far)

        # Local Hox body-plan coordinates stored in h[..., :dim]:
        # Purely local, translation-invariant relative frame reconciled via neighbor displacements
        # (coord_i <- mean_j(coord_j + (pos_i - pos_j))). Zero global (x, y) fed to the network!
        coord = h[..., :dim]
        # r[b, i, j] = pos_j - pos_i, so pos_i - pos_j = -r
        w_sum_hox = w_near.sum(dim=-1, keepdim=True)  # (B, N, 1)
        coord_from_nb = (torch.bmm(w_near, coord) - (w_near.unsqueeze(-1) * r).sum(dim=2)) / (
            w_sum_hox + 1e-4
        )
        has_nb = (w_sum_hox > 1e-3).to(pos.dtype)
        local_coord = torch.where(has_nb > 0.5, 0.5 * coord + 0.5 * coord_from_nb, coord)

        # Each cell reads its own DNA at its local Hox coordinate + tiny +/- stencil offsets
        # (purely local biological gene-expression readout: "should tissue exist right next to me?")
        probe_d = 0.14 * s
        probes: list[torch.Tensor] = [torch.sigmoid(dna_field(local_coord, dna)).unsqueeze(-1)]
        for axis in range(dim):
            offset = torch.zeros_like(local_coord)
            offset[..., axis] = probe_d
            probes.append(torch.sigmoid(dna_field(local_coord + offset, dna)).unsqueeze(-1))
            probes.append(torch.sigmoid(dna_field(local_coord - offset, dna)).unsqueeze(-1))
        dna_stencil = torch.cat(probes, dim=-1)  # (B, N, 1 + 2*D)

        dna_exp = dna.unsqueeze(1).expand(bsz, n_slots, self.dna_dim)
        percept = torch.cat(
            [
                h_p,
                mean_near,
                mean_far,
                *grads,
                torch.log1p(ws_near),
                torch.log1p(ws_far),
                local_coord / s,
                dna_stencil,
                dna_exp,
            ],
            dim=-1,
        )
        if self.death_logit:
            feats = self.cell_mlp[:-1](percept)
            raw = self.cell_mlp[-1](feats)
            death_prob = torch.sigmoid(self.death_head(feats).squeeze(-1))
        else:
            raw = self.cell_mlp(percept)

        c = self.channels
        dh = 0.40 * torch.tanh(raw[..., :c])
        dpos = 0.08 * s * torch.tanh(raw[..., c : c + dim])
        div_logit = raw[..., c + dim]
        div_dir = F.normalize(raw[..., c + dim + 1 : c + 2 * dim + 1] + 1e-4, dim=-1)
        bud_dh = 0.35 * torch.tanh(raw[..., c + 2 * dim + 1 :])

        # Short-range steric cell-membrane repulsion prevents collapse
        rep_mag = F.relu(repel_r - dist) * alive_j * not_self
        f_rep = -(rep_mag.unsqueeze(-1) * dir_unit).sum(dim=2)  # (B, N, D)

        if self.training and fire_rate < 1.0:
            upd_mask = (torch.rand((bsz, n_slots, 1), device=device) < fire_rate).to(pos.dtype)
        else:
            upd_mask = torch.ones((bsz, n_slots, 1), device=device, dtype=pos.dtype)

        alive_col = alive.unsqueeze(-1)
        soft_wall = -0.25 * F.relu(pos.abs() - 1.2) * pos.sign()
        chemo = torch.stack(
            [dna_stencil[..., 1 + 2 * a] - dna_stencil[..., 2 + 2 * a] for a in range(dim)], dim=-1
        ) * (1.0 - dna_stencil[..., :1])
        long_range = torch.zeros_like(chemo)
        if self.lr_chemo > 0.0:
            for rad in (s * r_ for r_ in self.lr_radii):
                for axis in range(dim):
                    offset = torch.zeros_like(local_coord)
                    offset[..., axis] = rad
                    d_ax = torch.sigmoid(dna_field(local_coord + offset, dna)) - torch.sigmoid(
                        dna_field(local_coord - offset, dna)
                    )
                    long_range[..., axis] += d_ax * (1.0 - dna_stencil[..., 0])
            long_range = self.lr_chemo * long_range
        if self.fill_attract > 0.0:
            pull = self._fill_pull(pos, local_coord, alive, dna, dna_field)
            if self.fill_gate > 0.0:
                pull = pull * (1.0 - self.fill_gate * dna_stencil[..., :1])
            long_range = long_range + self.fill_attract * pull
        step_disp = (
            dpos * upd_mask + 0.28 * f_rep + s * self.chemotaxis * chemo + s * long_range + soft_wall
        ) * alive_col
        pos_next = (pos + step_disp) * alive_col

        # Update chemistry: channels [0..dim) track local relative Hox coord; [dim..C) are free
        h_chem = (h[..., dim:] * (1.0 - 0.14 * upd_mask) + dh[..., dim:] * upd_mask) * alive_col
        coord_next = (local_coord + step_disp) * alive_col
        h_next = torch.cat([coord_next, h_chem], dim=-1)
        alive_next = alive.clone()
        mass_next = mass.clone()

        # Apoptosis: hard mask (positions carry the gradient); freed slots are reusable by births
        # below (they pick free slots from the post-death `alive`). Never kills below 8 cells.
        if self.death_p > 0.0 or self.death_logit:
            if self._low is None or self._low.shape != alive.shape:
                self._low = torch.zeros_like(alive)
            low = ((dna_stencil[..., 0] < self.death_p) & (alive > 0.5)).to(alive.dtype)
            self._low = (self._low + 1.0) * low
            dies = self._low >= self.death_k if self.death_p > 0.0 else low < 0.0
            if self.death_logit:
                dies = dies | ((death_prob > 0.5) & (alive > 0.5))
            dies = dies & (alive.sum(dim=1, keepdim=True) > 8.0)
            dies_f = dies.to(alive.dtype)
            keep = 1.0 - dies_f
            if self.death_logit:  # value 1 - dies, gradient flows into death_prob via mass
                keep = keep + death_prob.detach() - death_prob
            self._low = self._low.detach() * (1.0 - dies_f)
            self.last_deaths = dies_f.sum().detach()  # tensor (no host sync), for logging
            hard_keep = 1.0 - dies_f
            alive_next = alive * hard_keep
            alive = alive_next.clone()  # parents/free slots below see the post-death state
            mass_next = mass * keep
            pos_next = pos_next * hard_keep.unsqueeze(-1)
            h_next = h_next * hard_keep.unsqueeze(-1)

        # True Mitosis: living cells with div_prob > 0.5 bud daughter cells into dormant slots
        total_births = 0
        if allow_mitosis and max_births > 0:
            div_prob = torch.sigmoid(div_logit)
            # Only living cells can divide; mask dead slots out with -1
            scores = torch.where(alive > 0.5, div_prob, torch.full_like(div_prob, -1.0))

            pos_out = pos_next.clone()
            h_out = h_next.clone()
            for b in range(bsz):
                free_slots = torch.nonzero(alive[b] < 0.5, as_tuple=False).squeeze(-1)
                if free_slots.numel() == 0:
                    continue
                want = torch.nonzero(scores[b] > 0.5, as_tuple=False).squeeze(-1)
                if want.numel() == 0:
                    continue
                k = min(int(free_slots.numel()), int(want.numel()), max_births)
                if k == 0:
                    continue
                top_local = torch.topk(scores[b, want], k=k).indices
                parents = want[top_local]
                children = free_slots[:k]

                # Daughter inherits parent's local Hox coord + relative bud offset
                bud_offset = 0.095 * s * div_dir[b, parents]
                pos_out[b, children] = pos_next[b, parents] + bud_offset
                child_h = h_next[b, parents] + bud_dh[b, parents]
                child_h[:, :dim] = h_next[b, parents, :dim] + bud_offset
                h_out[b, children] = child_h
                alive_next[b, children] = 1.0
                # Straight-through mass keeps gradients flowing cleanly into div_logit
                p_prob = div_prob[b, parents]
                mass_next[b, children] = 1.0 - p_prob.detach() + p_prob
                total_births += k

            pos_next = pos_out
            h_next = h_out

        return pos_next, h_next, alive_next, mass_next, total_births

    def rollout(
        self,
        pos: torch.Tensor,
        h: torch.Tensor,
        alive: torch.Tensor,
        mass: torch.Tensor,
        dna: torch.Tensor,
        dna_field: DNAField,
        steps: int,
        max_births: int = 8,
        fire_rate: float = 0.85,
        checkpoint: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, int]:
        """checkpoint: recompute each tick in backward (memory ~ one tick; ~+30% time)."""
        births = 0
        for _ in range(steps):
            if checkpoint and torch.is_grad_enabled():
                nb: list[int] = []

                def tick(p, hh, a, m, z, nb=nb):
                    out = self.step(
                        p, hh, a, m, z, dna_field, max_births=max_births, fire_rate=fire_rate
                    )
                    nb[:] = [out[4]]
                    return out[:4]

                pos, h, alive, mass = torch.utils.checkpoint.checkpoint(
                    tick, pos, h, alive, mass, dna, use_reentrant=False
                )
                births += nb[0]
                continue
            pos, h, alive, mass, b_step = self.step(
                pos,
                h,
                alive,
                mass,
                dna,
                dna_field,
                max_births=max_births,
                fire_rate=fire_rate,
            )
            births += b_step
        return pos, h, alive, mass, births


def dna_field_loss(
    dna_field: DNAField, dna: torch.Tensor, target: torch.Tensor, n_neg: int = 384
) -> torch.Tensor:
    """Direct point-cloud occupancy supervision with hard negatives for holes, clefts & limbs."""
    bsz, n_pos, dim = target.shape
    device = target.device

    # Positive points: target cloud with tiny jitter
    pos_pts = target + 0.02 * torch.randn_like(target)

    # Hard negatives: 1/3 chord midpoints (carves torus holes & arm clefts),
    # 1/3 near-surface offsets (sharpens ears, spouts, thin limbs), 1/3 global uniform.
    n_mid = n_neg // 3
    n_near = n_neg // 3
    n_glob = n_neg - n_mid - n_near
    perm_a = torch.randint(0, n_pos, (n_mid,), device=device)
    perm_b = torch.randint(0, n_pos, (n_mid,), device=device)
    mid_pts = 0.5 * (target[:, perm_a] + target[:, perm_b]) + 0.04 * torch.randn(
        (bsz, n_mid, dim), device=device
    )
    perm_c = torch.randint(0, n_pos, (n_near,), device=device)
    near_pts = target[:, perm_c] + 0.16 * torch.randn((bsz, n_near, dim), device=device)
    glob_pts = torch.empty((bsz, n_glob, dim), device=device).uniform_(-1.05, 1.05)

    q_pts = torch.cat([mid_pts, near_pts, glob_pts], dim=1)
    diff = q_pts.unsqueeze(2) - target.unsqueeze(1)
    min_d = torch.sqrt((diff * diff).sum(dim=-1).min(dim=2).values + 1e-6)
    q_labels = (min_d < 0.095).to(target.dtype)

    pts = torch.cat([pos_pts, q_pts], dim=1)
    labels = torch.cat([torch.ones((bsz, n_pos), device=device), q_labels], dim=1)
    logits = dna_field(pts, dna)
    return F.binary_cross_entropy_with_logits(logits, labels)


def weighted_chamfer_loss(
    pos: torch.Tensor,
    alive: torch.Tensor,
    mass: torch.Tensor,
    target: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Bidirectional Chamfer distance between living cells and target cloud + cell count loss.

    Returns (chamfer, count_loss).
    """
    bsz, n_slots, _ = pos.shape
    n_tgt = target.shape[1]

    # Pairwise squared distances: (B, N_cells, N_target)
    diff = pos.unsqueeze(2) - target.unsqueeze(1)
    d2 = (diff * diff).sum(dim=-1)

    # 1) Target -> living cell: mean + top-24 worst-tip loss so sharp arms & spouts matter
    large = torch.full_like(d2, 1e4)
    d2_alive = torch.where(alive.unsqueeze(2) > 0.5, d2, large)
    t2c_each = d2_alive.min(dim=1).values  # (B, N_target)
    t2c_tips = torch.topk(t2c_each, k=min(24, n_tgt), dim=1).values.mean()
    t2c = 0.6 * t2c_each.mean() + 0.4 * t2c_tips

    # 2) Living cell -> nearest target (mean via STE mass + worst-24 spatial stray-cell push).
    # Use `alive` (not `mass`) for `c2t_stray` so it pushes stray cells spatially out of holes
    # and arm clefts without sending a division-killing gradient into `div_logit`.
    c2t_each = d2.min(dim=2).values  # (B, N_cells)
    m_sum = mass.sum(dim=1, keepdim=True).clamp(min=1.0)
    c2t_mean = ((c2t_each * mass).sum(dim=1, keepdim=True) / m_sum).mean()
    c2t_stray = torch.topk(c2t_each * alive, k=min(24, n_slots), dim=1).values.mean()
    c2t = 0.7 * c2t_mean + 0.3 * c2t_stray

    # 3) Cell count target (encourage growing up to ~n_tgt and self-limiting there)
    count_err = ((mass.sum(dim=1) / float(n_tgt)) - 1.0).pow(2).mean()
    return t2c + 1.35 * c2t, count_err


def sinkhorn_loss(
    pos: torch.Tensor,
    alive: torch.Tensor,
    mass: torch.Tensor,
    target: torch.Tensor,
    eps: float = 0.01,
    iters: int = 50,
) -> torch.Tensor:
    """Entropic optimal-transport cost between living cells and target points.

    Unlike Chamfer, each cell must carry an equal share of the target, so a blob that
    covers the shape (many cells per target point, cells in holes) is penalised.
    The transport plan is computed without grad (envelope theorem); grad flows via the cost.
    """
    w = mass * (alive > 0.5).to(pos.dtype)
    a = w / w.sum(dim=1, keepdim=True).clamp(min=1e-6)  # (B, N)
    b = torch.full(target.shape[:2], 1.0 / target.shape[1], device=pos.device, dtype=pos.dtype)
    cost = torch.cdist(pos, target).pow(2)  # (B, N, M)
    with torch.no_grad():
        log_a = torch.log(a.clamp(min=1e-12)); log_b = torch.log(b)
        dead = (a <= 0).unsqueeze(-1)
        k = (-cost / eps).masked_fill(dead, -1e9)
        f = torch.zeros_like(a); g = torch.zeros_like(b)
        for _ in range(iters):
            f = log_a - torch.logsumexp(k + g.unsqueeze(1), dim=2)
            g = log_b - torch.logsumexp(k + f.unsqueeze(2), dim=1)
        plan = torch.exp(k + f.unsqueeze(2) + g.unsqueeze(1)).masked_fill(dead, 0.0)
    return (plan * cost).sum(dim=(1, 2)).mean()


def amputate_batch(
    pos: torch.Tensor,
    h: torch.Tensor,
    alive: torch.Tensor,
    mass: torch.Tensor,
    frac_keep_min: float = 0.55,
    frac_keep_max: float = 0.78,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Slice off a random outer limb (~25-45% of living cells) from every organism in the batch."""
    bsz, n_slots, dim = pos.shape
    device = pos.device
    keep = alive > 0.5

    # Random unit cut direction per batch item
    angles = torch.rand((bsz,), device=device) * (2.0 * torch.pi)
    if dim == 2:
        dirs = torch.stack([torch.cos(angles), torch.sin(angles)], dim=-1)  # (B, 2)
    else:
        dirs = F.normalize(torch.randn((bsz, dim), device=device), dim=-1)

    proj = (pos * dirs.unsqueeze(1)).sum(dim=-1)  # (B, N)
    new_alive = alive.clone()
    new_mass = mass.clone()
    new_h = h.clone()
    new_pos = pos.clone()

    for b in range(bsz):
        live_idx = torch.nonzero(keep[b], as_tuple=False).squeeze(-1)
        if live_idx.numel() < 12:
            continue
        q = float(torch.empty(1).uniform_(frac_keep_min, frac_keep_max).item())
        thresh = torch.quantile(proj[b, live_idx], q)
        chopped = live_idx[proj[b, live_idx] > thresh]
        if chopped.numel() == 0:
            continue
        new_alive[b, chopped] = 0.0
        new_mass[b, chopped] = 0.0
        new_h[b, chopped] = 0.0
        new_pos[b, chopped] = 0.0

    return new_pos, new_h, new_alive, new_mass
