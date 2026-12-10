<h1 align="center">Mitosis NCA</h1>

<p align="center">
  <b>One cell divides into 256 and grows into any 3D mesh, with no cell knowing more than its neighbours.</b>
</p>

<p align="center">
  <img src="docs/readme/hero.svg" alt="A bunny, a helix and a trefoil knot each grow from a single cell into 256 cells; a slab is cut off each and the same rule regrows it" width="720">
</p>

Every cell runs the same tiny learned rule. It sees only its neighbours: no global position, no attention, no central decoder. Starting from one cell, the population divides and moves until it fills whatever mesh you give it, and grows back when you cut a piece off. The rule is trained once on random procedural shapes and then frozen: the bunny, helix and knot above were never seen in training.

## Drop a mesh, it grows

<p align="center">
  <img src="docs/readme/pipeline.svg" alt="A bunny mesh is sampled into 256 points, the points become a soft tissue map, and cells grow into the tissue" width="720">
</p>

The mesh is sampled into 256 evenly spread points. Each point becomes a soft blob, and together they form a **tissue map** that any cell can query at its own position: is there supposed to be tissue here? That is the only way the shape reaches the cells. Nothing is fine-tuned per mesh.

## What one cell does

<p align="center">
  <img src="docs/readme/cell.svg" alt="One cell senses its neighbours and seven tissue-map probes, a shared MLP decides, and the cell moves, buds a daughter, or updates its state" width="720">
</p>

Each step, in parallel on the GPU, every cell:

1. **Senses** its nearby neighbours' states, how crowded it is, and the tissue map at its own position and ±0.14 along each axis.
2. **Decides** with one shared MLP, the same 48k weights in every cell.
3. **Acts**: moves, buds a daughter in a chosen direction, and updates its 16-number internal state.

Simple fixed physics runs alongside: cells repel each other, drift up the tissue map, get pulled toward empty tissue, and stay inside a soft wall. The learned rule decides when to divide, where to bud, and how to spread out without piling up or leaving gaps. Without it, the same physics alone does 53% worse.

```python
points = farthest_point_sample(mesh, 256)
cells  = [seed_cell()]
for step in range(90):
    for cell in cells:                                   # all in parallel
        seen = sense(cell.neighbours, tissue_map(points, cell.position))
        move, divide, bud_dir, new_state = shared_mlp(seen)
        cell.move(move + physics(cell))
        if divide and len(cells) < 256:
            cells.append(cell.bud(bud_dir))
```

## Training

The rule is trained end to end through the whole growth: roll out the growth from one cell, compare the cells with the target shape (Chamfer distance + optimal transport), and backpropagate through every step. Each rollout then has a chunk cut off and keeps growing, and the regrown shape is scored too, which is what makes regeneration stable. Training uses only procedural shapes from five families; the test shapes are held out.

On ten held-out shapes the grown cells are on average 1.23× the error of a perfect 256-point sample of the true shape. Details: [`docs/exp_v5_log.md`](docs/exp_v5_log.md).

## Run it

```bash
cd web && bun install && bun run dev
```

Drop a `.glb`, `.obj` or `.ply`. Shift + drag to cut off a piece and watch it regrow. Needs WebGPU.

```bash
uv sync
uv run python scripts/train_3d.py --help                 # train
uv run python scripts/bench.py --ckpt runs/<run>/model.pt # evaluate
uv run python scripts/export_web.py --ckpt runs/<run>/model.pt --field-mode points \
  --fill-attract 1.5 --fill-k 128 --fill-rho 1.5          # -> web/public/weights.*
```

## Related work

- [Growing Neural Cellular Automata](https://distill.pub/2020/growing-ca/) (Mordvintsev et al., 2020): the origin of learned local rules that grow and regenerate, on a 2D pixel grid.
- [Growing 3D Artefacts and Functional Machines](https://arxiv.org/abs/2103.08737) (Sudhakaran et al., 2021): NCA on a 3D voxel grid, one model per structure.
- [Generative Cellular Automata](https://arxiv.org/abs/2103.04130) (Zhang et al., 2021): learned local updates that generate 3D voxel shapes.
- [Variational NCA](https://arxiv.org/abs/2201.12360) (Palm et al., 2022): cells double on a fixed schedule, inspired by mitosis.
- [Mesh NCA](https://arxiv.org/abs/2311.02820) (Pajouheshgar et al., 2023): NCA on mesh vertices, for textures.

What's different here: cells are free particles rather than grid cells, each one learns when and where to divide, and one frozen rule grows and regrows meshes it has never seen.
