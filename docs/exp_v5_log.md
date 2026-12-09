# Experiment v5 — results log

Every entry: what changed, command run, bench numbers (mean ± std over seeds), verdict.

## A1. The ruler: scripts/bench.py (bench v1) — baseline of the three checkpoints

**What changed (no model change):** new frozen benchmark + bug fixes.
Commands: `.venv/bin/python scripts/bench.py --ckpt runs/<run>/model.pt --out runs/bench/<run>.json`
for v4_ptsG, v4_chemoB, mitosis_3d_v3 (3 seeds, ~22 s per checkpoint on MPS; no speedup needed).

**Pipeline (matches shipped browser):** encoder z -> Adam fit of DNAField weights (lr 3e-3) + z (lr 0.02,
clamp +-1), 600 steps, 768 negatives/step on the 256 input points -> grow from 1 cell, 90 steps,
max_births 12, every cell updates each tick (browser has no fire-rate), checkpoint physics (sigma, repel_r,
chemotaxis; v4_ptsG: repel_r 0.11, chemotaxis 0.15). Regrow: README amputation (kill cells with x above the
65th percentile of x), then 36 more steps with the same field/z.

**Discrepancies vs browser (not removed, documented):**
- Browser grows WHILE the fit runs (Adam steps spread over frames, sim ticks at 12/s from the 1-cell seed);
  bench fits fully first, then grows 90 steps. So bench is the "converged genome" case.
- Browser GPU RNG (pcg) differs from torch RNG; the fit loss/queries are otherwise the same recipe.
- Browser input for built-in procedural shapes is 256 iid volume points (FPS is identity at 256); bench
  does the same (the old python test inputs were relaxed/blue-noise points, so legacy numbers shift slightly).
- Seeds: rollout is deterministic at fire_rate 1.0, so seeds only vary the fit (query sampling).
  Std therefore measures fit noise only, NOT training-run variance. Optional --z-noise adds more.

**Test set (BENCH_VERSION v1, seeds 777000+i):** bunny, teapot, starfish3d, torus (README four) +
out-of-family helix (web demo coil), trefoil knot tube, mug with handle (thin walls), letterE (thin plate),
twoblobs (disconnected), plate_hole (thin plate, off-centre hole). Dense reference = 8192 points. SDF shapes:
independent volume samples. bunny/teapot: the .bin files only hold 640 SURFACE points, so the reference is
those 640 densified to 8192 by local-triangle interpolation (surface only). Hence the very high "outside"
fraction for bunny/teapot: the model fills the volume while the reference is a surface; the noise floor
(draws from the surface) has outside 0.08, so it is a real mismatch, but read it as "volume vs surface".
Metrics: chamfer = mean of (cells->ref, ref->cells) mean NN distance; legacy = weighted_chamfer_loss vs the
256 inputs; outside = fraction of cells farther than 2x mean ref spacing from the ref; regrow chamfer after
amputation. Noise floor = 256 points drawn from the dense ref, 10 draws, drawn points removed from the ref
before scoring (otherwise they match themselves). Two floors: iid draw (spec) and farthest-point draw
(what a well-spread 256-cell model could reach; ~7% lower). A perfect model's regrow chamfer equals its chamfer.

### v4_ptsG (shipped), 3 seeds
| shape | chamfer (mean±std, 3 seeds) | floor iid | floor fps | chamfer/floor | c2r | r2c | legacy (floor) | outside (floor) | regrow chamfer |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| bunny | 0.0464 ± 0.0007 | 0.0285 | 0.0241 | 1.63 | 0.0348 | 0.0581 | 0.0151 (0.0110) | 0.798 (0.075) | 0.0456 ± 0.0003 |
| teapot | 0.0435 ± 0.0003 | 0.0289 | 0.0243 | 1.50 | 0.0329 | 0.0541 | 0.0117 (0.0111) | 0.820 (0.087) | 0.0436 ± 0.0003 |
| starfish3d | 0.0438 ± 0.0004 | 0.0433 | 0.0402 | 1.01 | 0.0210 | 0.0665 | 0.0165 (0.0188) | 0.042 (0.013) | 0.0443 ± 0.0003 |
| torus | 0.0612 ± 0.0004 | 0.0527 | 0.0493 | 1.16 | 0.0250 | 0.0975 | 0.0320 (0.0290) | 0.018 (0.010) | 0.0605 ± 0.0004 |
| helix | 0.0455 ± 0.0003 | 0.0417 | 0.0389 | 1.09 | 0.0259 | 0.0652 | 0.0242 (0.0178) | 0.115 (0.011) | 0.0467 ± 0.0002 |
| trefoil | 0.0422 ± 0.0004 | 0.0369 | 0.0347 | 1.14 | 0.0243 | 0.0601 | 0.0149 (0.0140) | 0.167 (0.007) | 0.0433 ± 0.0008 |
| mug | 0.0547 ± 0.0008 | 0.0525 | 0.0487 | 1.04 | 0.0254 | 0.0839 | 0.0219 (0.0300) | 0.039 (0.009) | 0.0544 ± 0.0006 |
| letterE | 0.0374 ± 0.0005 | 0.0268 | 0.0251 | 1.39 | 0.0254 | 0.0494 | 0.0119 (0.0077) | 0.414 (0.006) | 0.0378 ± 0.0004 |
| twoblobs | 0.1327 ± 0.0040 | 0.0316 | 0.0294 | 4.20 | 0.0232 | 0.2422 | 0.2931 (0.0096) | 0.216 (0.007) | 0.1334 ± 0.0028 |
| plate_hole | 0.0362 ± 0.0006 | 0.0330 | 0.0310 | 1.10 | 0.0194 | 0.0530 | 0.0140 (0.0112) | 0.129 (0.005) | 0.0365 ± 0.0004 |
| **mean all** | 0.0544 | 0.0376 | | 1.53 | 0.0257 | 0.0830 | 0.0455 (0.0160) | 0.276 (0.023) | 0.0546 |
| **mean readme4** | 0.0487 | 0.0384 | | 1.33 | 0.0284 | 0.0690 | 0.0188 (0.0175) | 0.420 (0.046) | 0.0485 |
| **mean ood** | 0.0581 | 0.0371 | | 1.66 | 0.0239 | 0.0923 | 0.0633 (0.0151) | 0.180 (0.007) | 0.0587 |

### Chamfer vs floor, all checkpoints (mean ± std over 3 seeds)
| shape | floor iid | floor fps | v4_ptsG | v4_chemoB | v3 | ptsG/floor | ptsG/fps-floor |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| bunny | 0.0285 | 0.0241 | 0.0464 ± 0.0007 | 0.0458 ± 0.0008 | 0.0584 ± 0.0001 | 1.63 | 1.93 |
| teapot | 0.0289 | 0.0243 | 0.0435 ± 0.0003 | 0.0438 ± 0.0005 | 0.0543 ± 0.0009 | 1.50 | 1.79 |
| starfish3d | 0.0433 | 0.0402 | 0.0438 ± 0.0004 | 0.0447 ± 0.0004 | 0.0479 ± 0.0003 | 1.01 | 1.09 |
| torus | 0.0527 | 0.0493 | 0.0612 ± 0.0004 | 0.0621 ± 0.0003 | 0.0910 ± 0.0009 | 1.16 | 1.24 |
| helix | 0.0417 | 0.0389 | 0.0455 ± 0.0003 | 0.0467 ± 0.0007 | 0.0860 ± 0.0007 | 1.09 | 1.17 |
| trefoil | 0.0369 | 0.0347 | 0.0422 ± 0.0004 | 0.0435 ± 0.0006 | 0.0619 ± 0.0006 | 1.14 | 1.21 |
| mug | 0.0525 | 0.0487 | 0.0547 ± 0.0008 | 0.0557 ± 0.0004 | 0.0862 ± 0.0000 | 1.04 | 1.12 |
| letterE | 0.0268 | 0.0251 | 0.0374 ± 0.0005 | 0.0398 ± 0.0005 | 0.0715 ± 0.0002 | 1.39 | 1.49 |
| twoblobs | 0.0316 | 0.0294 | 0.1327 ± 0.0040 | 0.1362 ± 0.0002 | 0.0822 ± 0.0010 | 4.20 | 4.52 |
| plate_hole | 0.0330 | 0.0310 | 0.0362 ± 0.0006 | 0.0389 ± 0.0005 | 0.0529 ± 0.0004 | 1.10 | 1.17 |
| **mean readme4** | 0.0384 | | 0.0487 | 0.0491 | 0.0629 | 1.33 | |
| **mean ood** | 0.0371 | | 0.0581 | 0.0601 | 0.0734 | 1.66 | |
| **mean all** | 0.0376 | | 0.0544 | 0.0557 | 0.0692 | 1.53 | |

Full tables / outside / legacy for the other two: runs/bench/*.json (gitignored).

**Verdict.**
- v4 is essentially AT the floor on starfish3d (1.01x), mug (1.04x), helix (1.09x), plate_hole (1.10x),
  trefoil/torus (1.14-1.16x): no meaningful headroom measured by chamfer there (and iid floor is not a hard
  bound: vs the fps floor these are 1.09-1.24x).
- Real headroom: **twoblobs 4.2x** (r2c 0.24: the disconnected second blob is never reached; v3 does better
  at 2.6x, so v4 regressed here), **bunny 1.63x / teapot 1.50x** (volume fill vs surface; outside ~0.8),
  **letterE 1.39x** (outside 0.41: cells spill off the thin plate).
- README's four shapes: mean 1.33x floor; out-of-family: 1.66x (1.15x without twoblobs).
- v4_ptsG vs v4_chemoB: 0.0544 vs 0.0557 mean chamfer. Per-shape seed std is ~0.0005, so ptsG is better by
  clearly more than fit noise on letterE/plate_hole (~5 sigma), by 1-2 sigma on helix/trefoil/torus/starfish/mug,
  equal on bunny/teapot/twoblobs;
  the mean gap (0.0013) is small and there is only one training run of each, so call it ptsG >= chemoB.
- v3 -> v4 is a large, real improvement on 9/10 shapes (mean 0.0692 -> 0.0544), except twoblobs.
- Old README legacy numbers (0.016-0.028) were within ~10% of the legacy floor here too
  (starfish 0.0165 vs floor 0.0188), consistent with the Fable review: legacy score cannot see what chamfer
  vs a dense ref sees (e.g. twoblobs legacy 0.29 vs floor 0.01 is the only large legacy signal).

**Bug fixes in the same change:**
- train_3d.py: validation was 8 procedural + the 4 held-out test shapes -> now procedural only (n_val=12,
  VAL_SEED 999001), assert train seed not in val/test seeds. Old best-checkpoint selection leaked test shapes.
  Note: val still uses the 60-gen ES proxy (cheap, batched), not the fit pipeline.
- eval_val_zero_shot: torch.manual_seed(0) now wrapped in bench.preserve_rng() (torch cpu/mps/cuda restored).
- diag_oracle.py: loads via bench.load_models (all physics constants incl. chemotaxis); rollouts 45 -> 90.
- eval_unseen_3d (stale ES / 45 steps / png) deleted; end of training now runs bench.run_bench
  (fit 600, 90 steps; --bench-seeds, default 1; writes runs/<run>/bench.json + summary.json).
  Smoke test: train_3d.py --steps 3 --init-from runs/v4_ptsG/model.pt ran end to end (val + bench).
- shapes3d.py: starfish/torus inside-functions exposed (no behaviour change).
