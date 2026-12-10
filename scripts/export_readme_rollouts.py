"""Export real rollouts for the README figures (docs/readme/data/*.json).

Runs the shipped pipeline (v4_ptsG + point-cloud field + fill_attract) through bench.py's
code paths, records per-step cell positions, then keeps a few keyframes per phase:
growth from one cell -> README amputation (x above the 65th percentile) -> regrowth.

Each cell is an "entity" with a stable id: birth frame, death frame, the position of its
ancestor in the previous keyframe (so a newborn buds from its parent) and its positions.

Usage:
  .venv/bin/python scripts/export_readme_rollouts.py --shapes bunny helix trefoil
"""

from __future__ import annotations

import json
from pathlib import Path

import bench
import numpy as np
import torch
import tyro
from bench import RunOpts, amputate_x, build_test_shape, load_models, pick_device, resolve_physics

from mitosis_nca.model import PointCloudField
from mitosis_nca.shapes3d import _fps_3d

ROOT = Path(__file__).resolve().parent.parent
GROW_KEYS = [0, 2, 3, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 28, 36, 50, 90]
REGROW_KEYS = [1, 2, 3, 4, 6, 8, 10, 14, 20, 40]


@torch.no_grad()
def record(models, name: str, seed: int, steps: int, regrow: int):
    """Per-state (pos, alive): growth steps 0..steps, the cut state, regrowth steps 1..regrow."""
    dev = next(models.nca.parameters()).device
    shape = build_test_shape(name)
    torch.manual_seed(1000 + seed)
    inp = torch.from_numpy(shape.inp).unsqueeze(0).to(dev)
    z = models.enc(inp)
    field = PointCloudField(inp, 0.095, 0.05)
    opts = RunOpts(
        steps=steps,
        regrow_steps=regrow,
        field_mode="points",
        fill_attract=1.5,
        fill_k=128,
        fill_rho=1.5,
    )
    nca, n_cells, max_births, _ = resolve_physics(models, opts)
    for k in ("fill_attract", "fill_rho", "fill_k"):
        setattr(nca, k, getattr(opts, k))
    state = nca.init_embryo(1, n_cells, dev)
    states = [state]
    for _ in range(steps):
        pos, h, alive, mass, _ = nca.step(*state, z, field, max_births=max_births)
        state = (pos, h, alive, mass)
        states.append(state)
    state = amputate_x(state)
    cut_idx = len(states)
    states.append(state)
    for _ in range(regrow):
        pos, h, alive, mass, _ = nca.step(*state, z, field, max_births=max_births)
        state = (pos, h, alive, mass)
        states.append(state)
    pos = np.stack([s[0][0].cpu().numpy() for s in states])
    alive = np.stack([(s[2][0] > 0.5).cpu().numpy() for s in states])
    return shape, pos, alive, cut_idx


def to_entities(pos, alive, key_states):
    """Entity per (slot, life). Newborn parent = nearest cell alive in the previous state."""
    T, N, _ = pos.shape
    ent_of = -np.ones((T, N), dtype=int)
    parent: list[int] = []
    birth_state: list[int] = []
    for t in range(T):
        for i in np.nonzero(alive[t])[0]:
            if t > 0 and alive[t - 1][i] and ent_of[t - 1][i] >= 0:
                ent_of[t][i] = ent_of[t - 1][i]
                continue
            ent_of[t][i] = len(parent)
            birth_state.append(t)
            if t == 0:
                parent.append(-1)
                continue
            prev = np.nonzero(alive[t - 1])[0]
            d = np.linalg.norm(pos[t - 1][prev] - pos[t][i], axis=1)
            parent.append(int(ent_of[t - 1][prev[d.argmin()]]))
    n_ent = len(parent)
    present = np.zeros((len(key_states), n_ent), dtype=bool)
    where = {}
    for f, t in enumerate(key_states):
        for i in np.nonzero(alive[t])[0]:
            e = ent_of[t][i]
            present[f][e] = True
            where[(f, e)] = pos[t][i]

    # position of any entity at any state (for ancestors)
    def at_state(e, t):
        idx = np.nonzero(ent_of[t] == e)[0]
        return pos[t][idx[0]] if len(idx) else None

    out = []
    for e in range(n_ent):
        frames = np.nonzero(present[:, e])[0]
        if len(frames) == 0:
            continue
        b, last = int(frames[0]), int(frames[-1])
        origin = None
        if b > 0:
            ts = key_states[b - 1]
            a = parent[e]
            while a >= 0 and at_state(a, ts) is None:
                a = parent[a]
            origin = at_state(a, ts) if a >= 0 else None
        out.append(
            {
                "e": e,
                "b": b,
                "last": last,
                "from": origin,
                "xyz": [where[(f, e)] for f in range(b, last + 1)],
            }
        )
    return out, ent_of


def mesh_surface(name: str):
    """The stored surface samples of a mesh shape, in the same frame as the 256 input points."""
    path = ROOT / f"assets/shapes/{name}.bin"
    if not path.exists():
        return None
    raw = np.fromfile(path, dtype="<f4").reshape(-1, 3)
    inp = _fps_3d(raw, bench.N_INPUT).astype(np.float32)
    c = inp.mean(axis=0, keepdims=True)
    s = 0.85 / (np.linalg.norm(inp - c, axis=1).max() + 1e-6)
    return (raw - c) * s


def rnd(a):
    return [round(float(v), 3) for v in a]


def main(
    shapes: list[str],
    ckpt: Path = ROOT / "runs/v4_ptsG/model.pt",
    out_dir: Path = ROOT / "docs/readme/data",
    seed: int = 0,
    steps: int = 90,
    regrow: int = 40,
) -> None:
    dev = pick_device()
    models = load_models(ckpt, dev)
    out_dir.mkdir(parents=True, exist_ok=True)
    for name in shapes:
        shape, pos, alive, cut_idx = record(models, name, seed, steps, regrow)
        key_states = [t for t in GROW_KEYS if t <= steps] + [cut_idx]
        key_states += [cut_idx + r for r in REGROW_KEYS if r <= regrow]
        ents, _ = to_entities(pos, alive, key_states)
        n_grow = len([t for t in GROW_KEYS if t <= steps])
        cut_frame = n_grow  # index of the amputated keyframe
        cut_x = float(np.quantile(pos[steps][alive[steps]][:, 0], bench.AMPUTATE_KEEP_Q))
        data = {
            "name": name,
            "ckpt": str(ckpt.relative_to(ROOT)),
            "physics": {"field": "points", "fill_attract": 1.5, "fill_k": 128, "fill_rho": 1.5},
            "keyStates": key_states,
            "cutFrame": cut_frame,
            "cutX": round(cut_x, 3),
            "counts": [int(alive[t].sum()) for t in key_states],
            "points": [rnd(p) for p in shape.inp],
            "mesh": None if (m := mesh_surface(name)) is None else [rnd(p) for p in m],
            "cells": [
                {
                    "b": e["b"],
                    "d": -1 if e["last"] == len(key_states) - 1 else e["last"] + 1,
                    "from": None if e["from"] is None else rnd(e["from"]),
                    "xyz": [rnd(p) for p in e["xyz"]],
                }
                for e in ents
            ],
        }
        path = out_dir / f"{name}.json"
        path.write_text(json.dumps(data, separators=(",", ":")))
        print(
            name,
            "counts",
            data["counts"],
            "cells",
            len(ents),
            f"{path.stat().st_size / 1024:.0f} KB",
        )


if __name__ == "__main__":
    tyro.cli(main)
