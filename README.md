# Mitosis NCA · 3D

A 75k-parameter **3D Neural Cellular Automaton** that grows a shape from **1 seed cell → 256 cells** by cell division, regrows amputated limbs, and **fine-tunes its genome to any dropped `.glb` / `.obj` / `.ply` mesh live on the GPU with TypeGPU**.

| Starfish | Torus | Teapot | Helix (unseen topology) |
| :---: | :---: | :---: | :---: |
| ![](docs/media/v4/web_Starfish.png) | ![](docs/media/v4/web_Torus.png) | ![](docs/media/v4/web_Teapot.png) | ![](docs/media/v4/web_Helix.png) |

None of these shapes are in the training set: the network trains only on procedurally generated creatures.

## How it works

- **Autonomous cells (`MitosisNCA`):** every cell runs the same small MLP on local information only: neighbour chemistry and gradients, crowding, a Hox-style local coordinate, and a 7-point readout of its genome around itself. Cells divide (budding daughters along a learned direction), move, and repel each other.
- **Genome (`DNAField`):** a tiny MLP `(xyz, 48-float DNA) → "tissue here?"`. Cells only ever query it at their own position.
- **Chemotaxis:** a fixed physics rule pushes each cell up the gradient of its genome's occupancy, so the body follows whatever the genome says.
- **Browser fine-tune, all on GPU (`web/src/lib/genome.ts`):** dropping a mesh runs the PointNet `ShapeEncoder` for an initial DNA guess, then 600 Adam steps that train the genome's weights + DNA on the mesh's occupancy, written in place into the buffers the simulation reads. Each step is 2 compute dispatches: query sampling, labelling, forward and backward on GPU; then reduction and Adam. Cells react live while the genome trains.
- **Regrowth:** chopping off cells leaves an open boundary; neighbours divide until the gap fills.

## Results (`v4_ptsG`, shipped in `web/public/weights.bin`)

Weighted Chamfer after 90 growth steps (lower is better):

| Shape | v3 + DNA-only ES (old browser) | v4 + GPU genome fine-tune (now) |
| :--- | :---: | :---: |
| Starfish (5 arms; training has 3/4/6) | 0.039 | **0.018** |
| Torus | 0.074 | **0.028** |
| Stanford Bunny | 0.052 | **0.016** |
| Utah Teapot | 0.041 | **0.017** |
| Mean over 8 (4 above + 4 unseen procedural) | 0.047 | **0.026** |

v3 grew the same ellipsoid blob for every input; see `docs/media/v4/diag_v3_blobs.png` and `docs/exp_v4_plan.md` for the diagnosis.

## Run the web app

```bash
cd web
bun install
bun run dev
```

- **Drag** to orbit · **Scroll** to zoom · **Shift + drag** to amputate
- **Drop any `.glb`, `.obj`, or `.ply`** to fine-tune the genome to it; **+200 Fine-tune Steps** continues training
- Needs a WebGPU browser (recent Chrome / Edge / Safari)

## Train, diagnose, export (Python / `uv`)

```bash
uv sync
# fine-tune from an existing checkpoint (the recipe that produced v4_ptsG, from v4_chemoB)
uv run python scripts/train_3d.py --run-name v4_ptsG --init-from runs/v4_chemoB/model.pt \
  --steps 800 --batch-size 12 --t-grow 45 --t-regrow 24 --fire-rate 1.0 --max-births-train 12 \
  --lr 1e-4 --enc-lr-factor 0 --deep-supervision --rotate-augment --surface-frac 0.25 \
  --chemotaxis 0.15 --repel-r 0.11 --point-field --ot-weight 1.0 --val-every 100
# score + render: old ES pipeline vs per-mesh genome fit vs point-field oracle, steps 20..300
uv run python scripts/diag_long.py --ckpt runs/v4_ptsG/model.pt --out runs/diag.png
uv run python scripts/export_web.py --ckpt runs/v4_ptsG/model.pt
```

Physics constants (`sigma_near/far`, `repel_r`, `chemotaxis`) are stored in the checkpoint and exported to `weights.json`; the WGSL sim reads them from there.

| Script | Purpose |
| :--- | :--- |
| `scripts/train_3d.py` | Train / fine-tune; picks the checkpoint on a fixed validation set that mirrors the browser |
| `scripts/diag_long.py` | Long-horizon Chamfer + side-by-side renders |
| `scripts/diag_oracle.py` | Does DNA matter? Zero / random / gradient-oracle DNA |
| `scripts/train_field.py` | Encoder + genome field only (no rollouts) |
| `scripts/export_web.py` | Pack weights for the browser |
