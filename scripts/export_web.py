from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
import torch
import tyro

ROOT_DIR = Path(__file__).resolve().parent.parent


@dataclass
class ExportConfig:
    """Export trained 3D (ShapeEncoder, DNAField, MitosisNCA) checkpoint to float32 binary."""

    ckpt: Path = ROOT_DIR / "runs/mitosis_3d_v1/model.pt"
    """Path to saved 3D checkpoint."""
    out_dir: Path = ROOT_DIR / "web/public"
    """Output folder for weights.bin and weights.json."""
    fill_attract: float | None = None
    """Override the checkpoint's fill_attract (pull toward under-filled tissue; None = as saved)."""
    fill_k: int | None = None
    """Override fill_k (random probe points per step)."""
    fill_rho: float | None = None
    """Override fill_rho (cell density counted as filled)."""
    fill_sigma: float | None = None
    """Override fill_sigma (density kernel width)."""
    fill_gate: float | None = None
    """Override fill_gate (1 = scale the pull by 1 - own field occupancy)."""
    field_mode: Literal["fit", "points"] = "fit"
    """'fit' = browser fits a DNAField genome per mesh (default, manifest unchanged); 'points' = the
    browser evaluates PointCloudField over the 256 input points (no fit, growth starts at once)."""
    pc_radius: float = 0.095
    """PointCloudField radius (points mode only)."""
    pc_width: float = 0.05
    """PointCloudField width (points mode only)."""


def main() -> None:
    cfg = tyro.cli(ExportConfig)
    raw = torch.load(cfg.ckpt, map_location="cpu", weights_only=False)
    meta = dict(raw["config"])
    for key in ("fill_attract", "fill_k", "fill_rho", "fill_sigma", "fill_gate"):
        val = getattr(cfg, key)
        if val is not None:
            meta[key] = val

    chunks: list[np.ndarray] = []
    offsets: dict[str, int] = {}
    cursor = 0

    for section in ("encoder", "dna_field", "nca"):
        sd: dict[str, torch.Tensor] = raw[section]
        for key, tensor in sd.items():
            full_key = f"{section}.{key}"
            arr = tensor.detach().cpu().float().contiguous().numpy().reshape(-1)
            offsets[full_key] = cursor
            chunks.append(arr)
            cursor += int(arr.size)

    packed = np.concatenate(chunks).astype("<f4")
    cfg.out_dir.mkdir(parents=True, exist_ok=True)
    bin_path = cfg.out_dir / "weights.bin"
    json_path = cfg.out_dir / "weights.json"
    packed.tofile(bin_path)

    manifest = {
        "dim": 3,
        "max_cells": int(meta.get("max_cells", 256)),
        "dna_dim": int(meta.get("dna_dim", 48)),
        "channels": int(meta.get("channels", 16)),
        "hidden": int(meta.get("hidden", 128)),
        "dna_hidden": int(meta.get("dna_hidden", 64)),
        "sigma_near": float(meta.get("sigma_near", 0.22)),
        "sigma_far": float(meta.get("sigma_far", 0.52)),
        "repel_r": float(meta.get("repel_r", 0.14)),
        "chemotaxis": float(meta.get("chemotaxis", 0.0)),
        "total_floats": cursor,
        "offsets": offsets,
    }
    # Opt-in fill_attract physics: only written when on, so older manifests stay valid.
    if float(meta.get("fill_attract", 0.0)) > 0.0:
        manifest["fill_attract"] = float(meta["fill_attract"])
        manifest["fill_k"] = int(meta.get("fill_k", 32))
        manifest["fill_rho"] = float(meta.get("fill_rho", 3.0))
        manifest["fill_sigma"] = float(meta.get("fill_sigma", 0.12))
        manifest["fill_gate"] = float(meta.get("fill_gate", 0.0))
    # Opt-in point-cloud field: only written when on, so default exports stay byte-identical.
    if cfg.field_mode == "points":
        manifest["field_mode"] = "points"
        manifest["pc_radius"] = cfg.pc_radius
        manifest["pc_width"] = cfg.pc_width
    json_path.write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"Exported {cursor:,} floats ({bin_path.stat().st_size:,} bytes) -> {bin_path}")


if __name__ == "__main__":
    main()
