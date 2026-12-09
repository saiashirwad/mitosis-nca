# Mitosis NCA · 3D

A 75k-parameter **3D DNA-conditioned Neural Cellular Automaton** that grows 3D shapes from **1 single seed cell → 256 cells** via true cell division (mitosis), regrows amputated limbs locally, and evolves a 48-float DNA genome **live in the browser with TypeGPU** for any dropped `.glb`, `.obj`, or `.ply` mesh.

![Unseen 3D Shapes — Grow, ES DNA, Amputate, Regrow](docs/media/eval_3d.png)

## How it works

- **Universal cell physics (`MitosisNCA`):** Every living cell runs the same shared 3-layer MLP using only local neighbor morphogen gradients, steric repulsion, neighbor-reconciled local Hox coordinates, and a local 7-point readout of its implicit `DNAField`.
- **True mitosis & regrowth:** Cells with `div_prob > 0.5` bud daughter cells along a learned 3D polarity vector. Chopping off cells leaves an open boundary that triggers local daughter births until the missing region fills back in.
- **In-browser live specialization (TypeGPU):** Dropping any `.glb` / `.obj` / `.ply` runs a 2 ms PointNet `ShapeEncoder` guess followed by 64-candidate parallel **Evolution Strategies (ES)** in WebGPU compute shaders (`web/src/lib/dna.ts`) — zero backprop in WGSL.

## Held-out 3D benchmarks (`mitosis_3d_v3`, Tesla T4, 75,288 params)

| Unseen 3D shape | Zero-shot Chamfer | After 80-gen ES DNA | Regrown after 35% chop | Daughter cells born |
| :--- | :---: | :---: | :---: | :---: |
| **Starfish 3D** | `0.0389` | `0.0419` | `0.0391` | `+90` |
| **Torus** | `0.0631` | `0.0677` | `0.0744` | `+90` |
| **Stanford Bunny** | `0.0589` | `0.0412` | `0.0452` | `+90` |
| **Utah Teapot** | `0.0504` | `0.0412` | `0.0468` | `+90` |

*Honest note:* 256 cells with `repel_r = 0.14` capture overall 3D form, limbs, and regrowth cleanly, while deep hollow cavities (like the Torus center hole) still partially fill due to dense steric packing.

## Run the interactive TypeGPU web app

```bash
cd web
bun install
bun run dev
```

- **Drag** to orbit · **Scroll** to zoom · **Shift + drag** (or `2`) to amputate limbs in 3D
- **Drop any `.glb`, `.obj`, or `.ply`** onto the canvas to evolve its 48-float DNA live on GPU

## Train & export weights (Python / `uv`)

```bash
uv sync
uv run python scripts/train_3d.py --run-name mitosis_3d_v3 --steps 900 --batch-size 12
uv run python scripts/export_web.py --ckpt runs/mitosis_3d_v3/model.pt
```
