# README figures

Animated, zero-JS SVGs built with [svjeez](https://github.com/saiashirwad/svjeez). Light and dark follow the viewer's theme.

| Figure | Source | Shows |
| --- | --- | --- |
| `hero.svg` | `scenes/hero.ts` | bunny, helix, trefoil: one cell grows, a slab is cut off, it regrows |
| `cell.svg` | `scenes/cell.ts` | what one cell senses, decides and does (schematic) |
| `pipeline.svg` | `scenes/pipeline.ts` | mesh, 256 points, tissue map, cells growing in |

## Data

`data/*.json` is real model output, not a mock-up. Regenerate it from the repo root:

```bash
PYTHONPATH=scripts .venv/bin/python scripts/export_readme_rollouts.py --shapes bunny helix trefoil
```

It runs `runs/v4_ptsG/model.pt` with the shipped physics (point-cloud field, `fill_attract 1.5`, `fill_k 128`, `fill_rho 1.5`): 90 growth steps from one cell, the bench amputation (cells above the 65th percentile of x), then 40 regrowth steps. About 30 keyframes are kept, coordinates are rounded to 3 decimals, and each cell keeps a stable identity and the position of its parent so a newborn buds from it.

## Build

Needs [bun](https://bun.sh) and a local svjeez checkout (default `~/code/svjeez`, override with `SVJEEZ=...`). The first build fetches Geist from Google Fonts and caches it; the SVGs embed a subset.

```bash
docs/readme/build.sh          # writes hero.svg, cell.svg, pipeline.svg
docs/readme/build.sh check    # svjeez lint: expect 0 errors, 0 warnings
```

`build.sh` links the checkout into `docs/readme/node_modules` (git-ignored) so the scenes can `import "svjeez"`, then runs svjeez from source with `bun --conditions @svjeez/source`. To preview a scene with a scrubber: `bun --conditions @svjeez/source ~/code/svjeez/packages/svjeez/src/cli.ts dev scenes/hero.ts`.
