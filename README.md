# Mitosis NCA · 3D

One seed cell divides into 256 and grows into **any 3D mesh you drop in the browser**. The genome is fine-tuned live on the GPU with TypeGPU.

| Starfish | Torus | Teapot | Helix |
| :---: | :---: | :---: | :---: |
| ![](docs/media/v4/web_Starfish.png) | ![](docs/media/v4/web_Torus.png) | ![](docs/media/v4/web_Teapot.png) | ![](docs/media/v4/web_Helix.png) |

None of these are in the training set (training uses procedural creatures only).

## How it works

```mermaid
flowchart LR
  M[Dropped mesh] --> E[Encoder<br/>initial DNA]
  E --> G[Genome fine-tune<br/>600 Adam steps · GPU]
  G -->|"tissue here?"| C[256 autonomous cells<br/>divide · move · repel]
  C -->|query own position| G
```

Each cell sees only its neighbours and its genome at its own position, and drifts toward where the genome says tissue belongs.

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
