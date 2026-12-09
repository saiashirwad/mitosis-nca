# Mitosis NCA · 3D

One seed cell divides into 256 and grows into **any 3D mesh you drop in the browser**. The genome is fine-tuned live on the GPU with TypeGPU.

| Starfish | Torus | Teapot | Helix |
| :---: | :---: | :---: | :---: |
| ![](docs/media/v4/web_Starfish.png) | ![](docs/media/v4/web_Torus.png) | ![](docs/media/v4/web_Teapot.png) | ![](docs/media/v4/web_Helix.png) |

None of these are in the training set (training uses procedural creatures only).

## How it works

A PointNet encodes the mesh into a latent `z`. An occupancy field `f(xyz, z)` is then fitted to that mesh at test time. A shared cell MLP, which sees only its neighbours and `f` at its own position, grows one seed cell into 256 that fill the field.

```mermaid
flowchart LR
  mesh["Mesh<br/>256 points"] --> enc["PointNet<br/>encoder"]
  enc -- "z ∈ ℝ⁴⁸ (init)" --> field["Occupancy field<br/>f(xyz, z) → p(tissue)"]
  mesh -. "test-time fit · BCE<br/>600 Adam steps on z + f" .-> field

  subgraph grow["Grow: 1 seed cell → 256"]
    nca["Shared cell MLP<br/>(neural cellular automaton)"] -- "move · divide · update state" --> cells(("cells"))
    cells -- "neighbour features" --> nca
  end
  field -- "p at the cell's own coord" --> nca

  classDef frozen fill:#444,stroke:#888,color:#fff
  classDef tuned fill:#b85c00,stroke:#ffa040,color:#fff
  class enc,nca frozen
  class field tuned
```

Gray is frozen in the browser; orange is re-fitted per mesh. Offline, all three are trained jointly on procedural shapes: BCE on the field, Chamfer + optimal transport on the grown cells, also after cutting a chunk off so it learns to regrow.

| | |
| :--- | :--- |
| **Cell sees** (204) | own state (16), Gaussian-weighted neighbour means and directional gradients at two radii (128), density (2), `z` (48) |
| **Cell's position** | its own coordinate estimate (3), agreed with neighbours; no global position |
| **Field probe** (7) | `p` at that coordinate and ±0.14 along each axis |
| **Cell outputs** (39) | state update (16), move (3), divide logit (1), bud direction (3), daughter state (16) |
| **Physics** | repulsion, drift up the field's gradient, soft wall; up to 12 divisions per tick |
| **Size** | encoder 20k · field 7.5k · cell MLP 48k params (75,288 floats in `web/public/weights.bin`) |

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
