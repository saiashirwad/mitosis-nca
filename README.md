# Mitosis NCA · 3D

One seed cell divides into 256 and grows into **any 3D mesh you drop in the browser**, on the GPU with TypeGPU. No per-mesh fitting: growth starts as soon as the mesh is dropped.

| Starfish | Torus | Teapot | Helix |
| :---: | :---: | :---: | :---: |
| ![](docs/media/v4/web_Starfish.png) | ![](docs/media/v4/web_Torus.png) | ![](docs/media/v4/web_Teapot.png) | ![](docs/media/v4/web_Helix.png) |

None of these are in the training set (training uses procedural creatures only).

## How it works

The mesh is sampled to 256 points. A PointNet encodes them into a latent `z`. The occupancy field is a soft union of balls around those same 256 points (no test-time fit). A shared cell MLP, which sees only its neighbours and the field at its own position, grows one seed cell into 256 that fill the field. A weak long-range pull (`fill_attract`) drags cells toward under-filled tissue.

```mermaid
flowchart LR
  mesh["Mesh<br/>256 points"] --> enc["PointNet<br/>encoder"]
  mesh -- "soft union of balls<br/>(no fit)" --> field["Occupancy field<br/>p(tissue) at any xyz"]
  enc -- "z ∈ ℝ⁴⁸" --> nca

  subgraph grow["Grow: 1 seed cell → 256"]
    nca["Shared cell MLP<br/>(neural cellular automaton)"] -- "move · divide · update state" --> cells(("cells"))
    cells -- "neighbour features" --> nca
  end
  field -- "p at the cell's own coord<br/>+ fill_attract pull" --> nca

  classDef frozen fill:#444,stroke:#888,color:#fff
  class enc,nca frozen
```

Everything learned is frozen in the browser. Offline, encoder, field and cell MLP are trained jointly on procedural shapes: BCE on the field, Chamfer + optimal transport on the grown cells, also after cutting a chunk off so it learns to regrow. The older mode (`export_web.py --field-mode fit`) instead fits a small DNAField MLP to each mesh in the browser; it is slower and no better on the bench.

| | |
| :--- | :--- |
| **Cell sees** (204) | own state (16), Gaussian-weighted neighbour means and directional gradients at two radii (128), density (2), `z` (48) |
| **Cell's position** | its own coordinate estimate (3), agreed with neighbours; no global position |
| **Field probe** (7) | soft occupancy from the 256 points at that coordinate and ±0.14 along each axis |
| **Cell outputs** (39) | state update (16), move (3), divide logit (1), bud direction (3), daughter state (16) |
| **Physics** | repulsion, drift up the field's gradient, `fill_attract` pull to under-filled tissue (k=128 nearest probes), soft wall; up to 12 divisions per tick |
| **Size** | encoder 20k · field MLP 7.5k (fit mode only) · cell MLP 48k params (75,288 floats in `web/public/weights.bin`) |

## Results

Chamfer distance of the 256 grown cells to the mesh after 90 steps, lower is better, mean over 3 seeds (std ≤ 0.004). "Floor" is a perfect 256-cell model: a second independent 256-point sample of the true shape. Shapes marked * are outside the training families. Full tables and every experiment: [`docs/exp_v5_log.md`](docs/exp_v5_log.md).

| | Floor | v3 | v4 (fitted) | **v5 (points + fill)** |
| :--- | :---: | :---: | :---: | :---: |
| Bunny | 0.028 | 0.058 | 0.046 | **0.041** |
| Teapot | 0.029 | 0.054 | 0.043 | **0.040** |
| Starfish | 0.043 | 0.048 | **0.044** | 0.046 |
| Torus | 0.053 | 0.091 | **0.061** | 0.065 |
| Helix* | 0.042 | 0.086 | 0.046 | **0.045** |
| Trefoil* | 0.037 | 0.062 | 0.042 | **0.039** |
| Mug* | 0.052 | 0.086 | **0.055** | 0.062 |
| Letter E* | 0.027 | 0.071 | 0.037 | **0.033** |
| Two blobs* | 0.032 | 0.082 | 0.133 | **0.049** |
| Plate with hole* | 0.033 | 0.053 | 0.036 | **0.035** |
| **Mean** (norm. to floor) | 0.038 | 0.069 (1.90x) | 0.054 (1.53x) | **0.045 (1.23x)** |

The numbers previously in this README (starfish 0.018, torus 0.028) were at the metric's own noise floor, so they could not show progress; this bench is stricter. v5 is a modest gain, driven mostly by the disconnected two-blobs shape (v4 fails there); excluding it, 1.23x to 1.19x (a small gain). Regressions: torus, mug and starfish are slightly worse than v4 (outside seed noise, but small). The bench shapes were also used to pick the v5 settings, so treat the v5 column as optimistic. Training changes (cell death, more cells, broader data, off-shape loss) did not help; see the log.

## Run

```bash
cd web && bun install && bun run dev
```

Drop a `.glb` / `.obj` / `.ply`. Shift + drag to amputate and watch it regrow. Needs WebGPU.

## Train & export

```bash
uv sync
uv run python scripts/train_3d.py --help                         # training / fine-tuning
uv run python scripts/bench.py --ckpt runs/<run>/model.pt         # honest eval (noise floor, 10 shapes)
# shipped browser default: point-cloud field + fill_attract
uv run python scripts/export_web.py --ckpt runs/v4_ptsG/model.pt --field-mode points \
  --fill-attract 1.5 --fill-k 128 --fill-rho 1.5                  # -> web/public/weights.bin/json
```

The v4 recipe and diagnosis are in [`docs/exp_v4_plan.md`](docs/exp_v4_plan.md); the v5 plan and outcome in [`docs/exp_v5_plan.md`](docs/exp_v5_plan.md).
