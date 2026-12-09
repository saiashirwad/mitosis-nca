# Mitosis NCA · 3D

One seed cell divides into 256 and grows into **any 3D mesh you drop in the browser**. The genome is fine-tuned live on the GPU with TypeGPU.

| Starfish | Torus | Teapot | Helix |
| :---: | :---: | :---: | :---: |
| ![](docs/media/v4/web_Starfish.png) | ![](docs/media/v4/web_Torus.png) | ![](docs/media/v4/web_Teapot.png) | ![](docs/media/v4/web_Helix.png) |

None of these are in the training set (training uses procedural creatures only).

## How it works

Three small MLPs, 75,288 floats in total (`web/public/weights.bin`). One forward pass per cell per tick, all on the GPU.

```mermaid
flowchart TB
  M["Dropped mesh"] -->|"vertices → 256 points (farthest-point sample)"| P["Target points"]

  subgraph enc["1 · ShapeEncoder (PointNet) · 19,952 params · runs once, CPU"]
    E1["per point: 3 → 64 → 64 → 64"] --> E2["max ‖ mean pool → 128"] --> E3["128 → 64 → 48, tanh"]
  end
  P --> E1
  E3 --> DNA["DNA · 48 floats"]

  subgraph field["2 · DNAField · 7,553 params"]
    F["(xyz, DNA) 51 → 64 → 64 → 1<br/>'is there tissue here?' logit"]
  end
  DNA --> F

  subgraph tune["Genome fine-tune · GPU · 600 Adam steps, 20 per frame, while cells grow"]
    Q["1,024 query points / step:<br/>on-mesh · chord midpoints · near-surface · uniform"] --> BCE["BCE vs. 'within 0.095 of a target point'"]
  end
  P --> Q
  F --> BCE
  BCE -. "updates DNA + all DNAField weights" .-> F

  subgraph cell["3 · Cell NCA · 47,783 params · every tick, every live cell (256 slots)"]
    IN["204-float percept:<br/>own state h (16) · neighbour means near/far (32)<br/>directional gradients (96) · log density (2)<br/>Hox coord (3) · 7-point DNAField probe (7) · DNA (48)"]
    IN --> MLP["204 → 128 → 128 → 39"]
    MLP --> OUT["Δh (16) · move (3) · divide logit (1)<br/>bud direction (3) · daughter Δh (16)"]
    OUT --> MOVE["position += move + repulsion<br/>+ chemotaxis up the probed field + soft wall"]
    OUT --> DIV["mitosis: up to 12 cells with p > 0.5<br/>bud a daughter 0.095 away"]
  end
  F -->|"probed at own Hox coord ± 0.14 on each axis"| IN
  DNA --> IN
```

A cell never sees global position. Its Hox coord (`h[0:3]`) is a running estimate reconciled with neighbours' coords, so it reads the genome only at "where it thinks it is". Everything else it knows comes from neighbours within two Gaussian radii (σ 0.22 near, 0.52 far).

## Results

Chamfer error after 90 steps (lower is better):

| | Starfish | Torus | Bunny | Teapot |
| :--- | :---: | :---: | :---: | :---: |
| v3 (old) | 0.039 | 0.074 | 0.052 | 0.041 |
| **v4** | **0.018** | **0.028** | **0.016** | **0.017** |

## Run

```bash
cd web && bun install && bun run dev
```

Drop a `.glb` / `.obj` / `.ply`. Shift + drag to amputate and watch it regrow. Needs WebGPU.

## Train & export

```bash
uv sync
uv run python scripts/train_3d.py --help                         # training / fine-tuning
uv run python scripts/diag_long.py --ckpt runs/<run>/model.pt    # score + render
uv run python scripts/export_web.py --ckpt runs/<run>/model.pt   # -> web/public/weights.bin
```

The v4 recipe and the diagnosis are in [`docs/exp_v4_plan.md`](docs/exp_v4_plan.md).
