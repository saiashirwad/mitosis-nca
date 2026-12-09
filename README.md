# Mitosis NCA · 3D

One seed cell divides into 256 and grows into **any 3D mesh you drop in the browser**. The genome is fine-tuned live on the GPU with TypeGPU.

| Starfish | Torus | Teapot | Helix |
| :---: | :---: | :---: | :---: |
| ![](docs/media/v4/web_Starfish.png) | ![](docs/media/v4/web_Torus.png) | ![](docs/media/v4/web_Teapot.png) | ![](docs/media/v4/web_Helix.png) |

None of these are in the training set (training uses procedural creatures only).

## How it works

Three small MLPs, 75,288 floats in total (`web/public/weights.bin`). One forward pass per cell per tick, all on the GPU.

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 400}}}%%
flowchart TB
  M["Dropped mesh"] -->|"farthest-point sample"| P["256 target points"]

  subgraph enc["1 · ShapeEncoder · 20k params · once, CPU"]
    E1["per point<br/>3 → 64 → 64 → 64"] --> E2["max ‖ mean pool<br/>→ 128"] --> E3["128 → 64 → 48<br/>tanh"]
  end
  P --> E1
  E3 --> DNA["DNA<br/>48 floats"]

  subgraph field["2 · DNAField · 7.5k params"]
    F["(xyz, DNA)<br/>51 → 64 → 64 → 1<br/>tissue here?"]
  end
  DNA --> F

  subgraph tune["Genome fine-tune · GPU"]
    Q["1,024 query points per step<br/>on-mesh · chord midpoints<br/>near-surface · uniform"] --> BCE["BCE vs.<br/>within 0.095 of mesh"]
  end
  P --> Q
  F --> BCE
  BCE -. "600 Adam steps<br/>update DNA + DNAField" .-> F

  subgraph cell["3 · Cell NCA · 48k params · every live cell, every tick"]
    IN["<b>Percept · 204</b><br/>own state h · 16<br/>neighbour means · 32<br/>directional gradients · 96<br/>log density · 2<br/>Hox coord · 3<br/>DNAField probes · 7<br/>DNA · 48"]
    IN --> MLP["<b>MLP</b><br/>204 → 128 → 128 → 39"]
    MLP --> OUT["<b>Outputs · 39</b><br/>Δh · 16<br/>move · 3<br/>divide logit · 1<br/>bud direction · 3<br/>daughter Δh · 16"]
    OUT --> MOVE["<b>Move</b><br/>own move<br/>+ repulsion<br/>+ chemotaxis up field<br/>+ soft wall"]
    OUT --> DIV["<b>Divide</b><br/>up to 12 cells with p > 0.5<br/>bud a daughter 0.095 away"]
  end
  F -->|"probed at Hox coord<br/>± 0.14 per axis"| IN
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
