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

## B. Eval-only ablations of v4_ptsG (no training)

**What changed:** bench.py got RunOpts / CLI flags (defaults reproduce A1 exactly; verified bunny and
twoblobs against runs/bench/v4_ptsG.json): `--nca-mode physics`, `--nca-z zero|mean`,
`--z-init mean`, `--seed-mode centroid|maxfield`, `--fit-steps`, `--shapes`.
model.py: `init_embryo(..., seed_pos=None)` optional seed position (default unchanged; the Hox coord
h[:, 0, :3] is set equal to the position, since coord = field-frame position).
Commands (3 seeds, all 10 shapes, checkpoint runs/v4_ptsG/model.pt, each ~25-50 s):
`.venv/bin/python scripts/bench.py <flags> --out runs/bench/v5B_<name>.json` with flags
B1 `--nca-mode physics`; B2 `--nca-z zero`; B2b `--nca-z mean`; B3 `--fit-steps {0,100,300}` and
`--z-init mean --fit-steps {0,100,300,600}`; B4 `--seed-mode centroid` / `maxfield`.
Per-run json in runs/bench/v5B_*.json (gitignored).

**Definitions.**
- B1 physics baseline: the cell MLP is replaced by RandomDivMLP: dh=0, dpos=0, bud_dh=0; per step exactly k
  random living cells divide (random bud direction), where k = the learned NCA's per-step birth count on
  the same fitted field (recorded separately for the 90 grow and 36 regrow steps). Steric repulsion,
  chemotaxis (0.15), soft wall unchanged. Random division makes its seed std real (not only fit noise).
- B2 / B2b: NCA input dna = 0 / mean encoder z over a training-like pool (512 procedural shapes, rng 42,
  25% shellified, 256 pts, no rotation); the field still uses the fitted z (BoundField wrapper).
- B3: fit starts from mean z instead of encoder z (encoder unused for the field init); NCA gets the
  fitted z as usual. fit0 = un-fitted DNAField at its start z (deterministic, std 0).
- B4 centroid: seed at the input point nearest the input centroid; maxfield: seed at the max-logit point of
  the fitted field on a 33^3 grid in [-1,1]. Default seed is the origin (= input centroid by normalisation).
- Headline = chamfer/floor (iid floor) averaged over the 10 shapes; "± std" is the std over the 3 seeds of
  that shape-mean. Seed noise is only the fit sampling, so it understates training-run variance.

### Summary (mean over all 10 shapes; base = v4_ptsG, same as A1)
| config | chamfer/floor all (mean±std seeds) | readme4 | ood | outside | regrow/floor | c2r | r2c |
|:--|:--:|:--:|:--:|:--:|:--:|:--:|:--:|
| base | 1.528 ± 0.019 | 1.33 | 1.66 | 0.276 | 1.535 ± 0.014 | 0.0257 | 0.0830 |
| B1_physics | 2.338 ± 0.063 | 1.86 | 2.66 | 0.342 | 2.863 ± 0.057 | 0.0313 | 0.1333 |
| B2_zero | 2.103 ± 0.033 | 1.73 | 2.35 | 0.309 | 2.077 ± 0.009 | 0.0272 | 0.1231 |
| B2b_meanz | 1.493 ± 0.093 | 1.39 | 1.56 | 0.319 | 1.627 ± 0.015 | 0.0278 | 0.0798 |
| B3_enc_fit0 | 2.238 ± 0.000 | 2.20 | 2.26 | 0.574 | 2.235 ± 0.000 | 0.0737 | 0.0846 |
| B3_enc_fit100 | 1.664 ± 0.015 | 1.40 | 1.84 | 0.341 | 1.686 ± 0.007 | 0.0335 | 0.0843 |
| B3_enc_fit300 | 1.553 ± 0.002 | 1.33 | 1.70 | 0.290 | 1.554 ± 0.008 | 0.0269 | 0.0835 |
| B3_mean_fit0 | 3.870 ± 0.000 | 3.26 | 4.28 | 0.779 | 3.843 ± 0.000 | 0.1178 | 0.1587 |
| B3_mean_fit100 | 1.814 ± 0.017 | 1.48 | 2.03 | 0.389 | 1.814 ± 0.012 | 0.0378 | 0.0913 |
| B3_mean_fit300 | 1.653 ± 0.003 | 1.40 | 1.82 | 0.320 | 1.653 ± 0.002 | 0.0294 | 0.0889 |
| B3_mean_fit600 | 1.617 ± 0.008 | 1.40 | 1.76 | 0.293 | 1.624 ± 0.000 | 0.0269 | 0.0887 |
| B4_centroid | 1.524 ± 0.007 | 1.32 | 1.66 | 0.292 | 1.546 ± 0.012 | 0.0264 | 0.0825 |
| B4_maxfield | 1.539 ± 0.010 | 1.33 | 1.68 | 0.277 | 1.557 ± 0.005 | 0.0261 | 0.0835 |

per-shape chamfer/floor
| shape | base | B1_physics | B2_zero | B2b_meanz | B3_enc_fit0 | B3_enc_fit100 | B3_enc_fit300 | B3_mean_fit0 | B3_mean_fit100 | B3_mean_fit300 | B3_mean_fit600 | B4_centroid | B4_maxfield |
|:--|:-:|:-:|:-:|:-:|:-:|:-:|:-:|:-:|:-:|:-:|:-:|:-:|:-:|
| bunny | 1.63 | 2.79 | 2.09 | 1.66 | 2.84 | 1.86 | 1.64 | 3.73 | 1.91 | 1.72 | 1.68 | 1.62 | 1.63 |
| teapot | 1.50 | 2.14 | 1.77 | 1.48 | 3.40 | 1.53 | 1.52 | 3.38 | 1.50 | 1.50 | 1.50 | 1.50 | 1.50 |
| starfish3d | 1.01 | 1.27 | 1.45 | 1.04 | 1.50 | 1.09 | 1.03 | 2.42 | 1.22 | 1.04 | 1.03 | 1.01 | 1.01 |
| torus | 1.16 | 1.23 | 1.61 | 1.36 | 1.07 | 1.12 | 1.12 | 3.50 | 1.32 | 1.35 | 1.37 | 1.16 | 1.16 |
| helix | 1.09 | 2.51 | 1.76 | 1.13 | 2.51 | 1.52 | 1.17 | 3.63 | 1.62 | 1.29 | 1.13 | 1.27 | 1.11 |
| trefoil | 1.14 | 2.65 | 2.23 | 1.24 | 2.68 | 1.57 | 1.27 | 3.81 | 1.97 | 1.42 | 1.20 | 1.15 | 1.16 |
| mug | 1.04 | 1.41 | 1.33 | 1.10 | 1.75 | 1.00 | 1.05 | 2.51 | 1.06 | 1.12 | 1.11 | 1.05 | 1.07 |
| letterE | 1.39 | 2.84 | 2.59 | 1.65 | 3.33 | 1.84 | 1.42 | 7.77 | 2.17 | 1.56 | 1.57 | 1.41 | 1.41 |
| twoblobs | 4.20 | 4.47 | 4.29 | 3.02 | 2.00 | 4.13 | 4.27 | 3.53 | 4.28 | 4.38 | 4.31 | 3.96 | 4.22 |
| plate_hole | 1.10 | 2.08 | 1.91 | 1.24 | 1.31 | 1.00 | 1.03 | 4.42 | 1.09 | 1.16 | 1.27 | 1.10 | 1.11 |

### Per-shape chamfer/floor
| shape | base | B1_physics | B2_zero | B2b_meanz | B3_enc_fit0 | B3_enc_fit100 | B3_enc_fit300 | B3_mean_fit0 | B3_mean_fit100 | B3_mean_fit300 | B3_mean_fit600 | B4_centroid | B4_maxfield |
|:--|:-:|:-:|:-:|:-:|:-:|:-:|:-:|:-:|:-:|:-:|:-:|:-:|:-:|
| bunny | 1.63 | 2.79 | 2.09 | 1.66 | 2.84 | 1.86 | 1.64 | 3.73 | 1.91 | 1.72 | 1.68 | 1.62 | 1.63 |
| teapot | 1.50 | 2.14 | 1.77 | 1.48 | 3.40 | 1.53 | 1.52 | 3.38 | 1.50 | 1.50 | 1.50 | 1.50 | 1.50 |
| starfish3d | 1.01 | 1.27 | 1.45 | 1.04 | 1.50 | 1.09 | 1.03 | 2.42 | 1.22 | 1.04 | 1.03 | 1.01 | 1.01 |
| torus | 1.16 | 1.23 | 1.61 | 1.36 | 1.07 | 1.12 | 1.12 | 3.50 | 1.32 | 1.35 | 1.37 | 1.16 | 1.16 |
| helix | 1.09 | 2.51 | 1.76 | 1.13 | 2.51 | 1.52 | 1.17 | 3.63 | 1.62 | 1.29 | 1.13 | 1.27 | 1.11 |
| trefoil | 1.14 | 2.65 | 2.23 | 1.24 | 2.68 | 1.57 | 1.27 | 3.81 | 1.97 | 1.42 | 1.20 | 1.15 | 1.16 |
| mug | 1.04 | 1.41 | 1.33 | 1.10 | 1.75 | 1.00 | 1.05 | 2.51 | 1.06 | 1.12 | 1.11 | 1.05 | 1.07 |
| letterE | 1.39 | 2.84 | 2.59 | 1.65 | 3.33 | 1.84 | 1.42 | 7.77 | 2.17 | 1.56 | 1.57 | 1.41 | 1.41 |
| twoblobs | 4.20 | 4.47 | 4.29 | 3.02 | 2.00 | 4.13 | 4.27 | 3.53 | 4.28 | 4.38 | 4.31 | 3.96 | 4.22 |
| plate_hole | 1.10 | 2.08 | 1.91 | 1.24 | 1.31 | 1.00 | 1.03 | 4.42 | 1.09 | 1.16 | 1.27 | 1.10 | 1.11 |

Per-shape seed std of chamfer/floor is ~0.005-0.03 for everything except twoblobs (base 0.13, B4 maxfield 0.13)
and B1 physics (0.03-0.2, random division). Differences below ~0.03 per shape / ~0.02 on the mean are noise.
n_cells is 256 (pool cap) for every config, so birth counts carry no information.

### Verdicts
- **Does the learned NCA matter? Yes, a lot.** Physics-only (chemotaxis + repulsion + wall + random division
  at the same birth schedule) scores 2.34 vs 1.53 (+53%), regrow 2.86 vs 1.54 (it cannot heal). The loss is
  concentrated on thin/curvy shapes: helix 1.09->2.51, trefoil 1.14->2.65, letterE 1.39->2.84,
  plate_hole 1.10->2.08, bunny 1.63->2.79. The hand-coded part already gets blobs about right:
  torus 1.23 (vs 1.16), starfish 1.27 (vs 1.01), twoblobs 4.47 (vs 4.20, so twoblobs is not an NCA failure). Caveat: the
  physics baseline uses random bud directions; a smarter hand-coded division would close some of the gap.
- **Does z matter to the NCA? Barely.** z=0 hurts (2.10 vs 1.53, out-of-distribution input), but the mean
  training z is as good as the real z overall: 1.49 ± 0.09 vs 1.53 ± 0.02 (noise). Per shape it is worse on
  letterE 1.65 vs 1.39, torus 1.36 vs 1.16, plate_hole 1.24 vs 1.10, trefoil 1.24 vs 1.14 (all several sigma),
  and better on twoblobs 3.02 vs 4.20 (twoblobs seed std is 0.13, but 1.2 apart is ~9 sigma; one checkpoint,
  treat as a lead not a result). So the NCA reads shape from the field stencil, not from z; z is mostly a
  "typical value" input, with a small shape-specific benefit on thin shapes.
- **Does the encoder matter after fitting? A little.** Mean-z field init: 1.62 vs 1.53 at 600 fit steps (+6%,
  4 sigma of 0.01 seed noise; worse mostly on torus, letterE, plate_hole), 1.65 vs 1.55 at 300, 1.81 vs 1.66 at
  100 steps, 3.87 vs 2.24 with no fit. The encoder is worth roughly 200-300 fit steps of head start.
- **Fit length:** enc z: 0 steps 2.24, 100 1.66, 300 1.55, 600 1.53. The curve is flat by ~300 (+1.6%), so
  the browser could halve the fit with a small loss. Note the un-fitted field wins on torus (1.07) and
  twoblobs (2.00): a blurry field makes cells cover the space, which a chamfer-to-reference rewards even
  though the field is wrong (outside 0.57 overall); watch for this in training changes.
- **Does seeding matter? No.** Seeding at the input point nearest the centroid: 1.524 vs 1.528 (identical);
  at the max-field point: 1.539 (+0.011, about 1 sigma, i.e. noise). helix is worse with the centroid
  point (1.27 vs 1.09, the nearest point sits on the coil side). twoblobs does not improve (3.96 / 4.22 vs
  4.20, std 0.13): a single seed in either blob cannot reach the other, so the cause is growth connectivity
  (cells only bud 0.095 from a parent), not the seed position. The origin seed falls outside the
  shape on twoblobs/torus/helix and is evidently handled fine by the NCA.

### Recommendations for C1-C4 (docs/exp_v5_plan.md)
- **C1 (train on fitted fields): yes, top priority.** The NCA is trained against PointCloudField but evaluated
  on the fitted DNAField; the learned NCA is worth +53% and degrades sharply when the field is blurry (fit0/
  fit100). Training on cached fitted fields (and mid-fit ones) removes the train/test mismatch.
- **C2 seed-inside-shape: drop the seed half** (no effect measured). Cell death is still worth a try for
  outside-fraction (letterE 0.41) but is unrelated to seeding; twoblobs needs something else (multi-seed,
  longer bud distance, or disconnected shapes in training).
- **C3 broader data (disconnected shapes, thin plates, surfaces):** yes; the headroom shapes are exactly the
  ones outside the procedural families (twoblobs 4.2x, letterE 1.4x, volume vs surface 1.5-1.6x).
- **C4 drop / meta-learn z: low-risk, modest value.** The NCA barely uses z, so z can be removed from the NCA
  input (48 fewer inputs, smaller shader). Keep the encoder only as field-init (+6% quality, ~2x faster
  fit); could meta-learn the field init instead. Do not expect a score gain from it.

## Colab timing (L4 vs local MPS), infra: scripts/colab_job.sh
What changed: only added scripts/colab_job.sh (no model/training logic). VM: Colab L4 (22 GB), torch 2.14 cu130.
Command (per batch size b in 12 32 64, 60 steps, one run each, so n=1 per cell; start/stop timing noise unquantified):
`scripts/colab_job.sh start -s mnca-probe -r timing -i runs/v4_ptsG/model.pt -- 'python scripts/train_3d.py --init-from runs/v4_ptsG/model.pt --steps 60 --t-grow 45 --fire-rate 1.0 --max-births-train 12 --point-field --val-every 1000 --bench-seeds 0 --run-name timing_b$b --batch-size $b'`
sec/step = (t@step50 - t@step1)/49 from the training log (excludes startup/val).

| device | batch | sec/step | sec/sample | peak mem |
| :--- | :---: | :---: | :---: | :---: |
| M5 MPS (runs_v4_ptsG.log, batch not recorded in log, ~12 assumed) | ? | 1.80 | - | - |
| L4 | 12 | 1.66 | 0.138 | ~5 GB |
| L4 | 32 | 3.23 | 0.101 | ~13 GB |
| L4 | 64 | OOM (22 GB) | - | >22 GB |

(The old "~1.6 s/step" for MPS is 1.80 by this formula on the same log; the MPS run overlapped other jobs, so treat as rough.)
Verdict: L4 is NOT faster per step than the M5 (1.66 vs ~1.8, similar), and batch is not free: batch 32 costs 1.95x
the time of batch 12 for 2.7x samples (1.37x throughput). GPU util was only ~18% at b12 (python/launch-bound) and ~48% at b32.
Batch 64 does not fit. Value of Colab = running extra experiments in parallel, not speed. For more throughput use batch ~32 max.

## Colab bench check
`scripts/colab_job.sh start ... -r bench_ptsG -i runs/v4_ptsG/model.pt -- 'python scripts/bench.py --ckpt runs/v4_ptsG/model.pt --seeds 3 --out runs/bench_ptsG/bench.json'` (cuda, 68 s; local MPS ~25-50 s).
v4_ptsG mean chamfer all: CUDA 0.0553 vs MPS 0.0544 (readme4 0.0494 vs 0.0487; ood 0.0591 vs 0.0581; twoblobs 0.1367 vs 0.1327).
Per-shape seed std is ~0.0005-0.004, so the ~0.001 device gap is ~1-2 sigma on the mean: roughly equal, but chaotic rollouts are not
bit-identical across devices, so only compare numbers measured on the same device. Fetch path (runs/<RUN>/ + log) verified end to end.
Session mnca-probe stopped; `colab sessions` shows none.

## C1. Train the NCA on browser-fitted fields (v5_C1) + equal-steps control (v5_C1ctrl)

**What changed:** scripts/train_3d.py + new scripts/fit_cache.py. A cache of 512 fitted fields
(shapes: procedural pool, surface_frac 0.25, random SO(3) rotation baked in; seed 43 stream) is built
once with the bench.fit_genome recipe (Adam, field lr 3e-3, z lr 0.02, 600 steps, 768 negatives,
z clamp), batched with stacked per-shape weights (bmm). Check: batched final loss 0.217 vs 0.224
sequential fit_genome on 3 shapes. Cost: **94 s for 512 fits** on MPS (0.18 s/field), saved to
runs/cache/fit_v4_ptsG_512_s42.pt (gitignored); reruns load it. In training, `--fit-frac 0.5` makes 6 of
12 batch items use their frozen cached field (output detached, like PointCloudField) AND their fitted z as
NCA DNA; the other 6 use the old path (encoder z + PointCloudField). Fitted items get no dna_noise;
l_dna and encoder only see the other 6. `--fit-val` validates on the fitted pipeline (12 val shapes, 600-step
fit once, since enc/field are frozen at enc_lr_factor 0).

**Recipe:** from runs/v4_ptsG/model.pt, ptsG's flags (taken from the checkpoint config): 800 steps, bs 12, lr 1e-4,
t_grow 45, t_regrow 24, fire 1.0, births 12, dna_noise .08, enc_lr_factor 0, deep supervision, saturation .05,
rotate, surface .25, point_field, ot 1.0, repel .11, chemotaxis .15, seed 42, val_every 100.
Commands (same for both, run sequentially; control differs only in `--fit-frac 0`):
`.venv/bin/python scripts/train_3d.py --run-name v5_C1 --steps 800 --init-from runs/v4_ptsG/model.pt ... --point-field --ot-weight 1.0 --bench-seeds 0 --fit-val --fit-frac 0.5 --fit-pool 512`
then `.venv/bin/python scripts/bench.py --ckpt runs/<run>/model.pt --seeds 3`. Logs: runs/logs/v5_C1.log, v5_C1ctrl.log.
Training time: C1 1301 s, ctrl 1253 s (fitted half adds ~4%).

**Checkpoint selection (important):** both use best-on-fitted-val with the init as a candidate.
- C1 val (fitted pipeline): init .0239, 100: **.0234 (selected)**, 200 .0252, 300 .0286, 400 .0305, 500 .0298, 600 .0278, 700 .0260, final worse than step 100.
  So the C1 model benched below is effectively the **step-100** checkpoint, not 800 steps.
- ctrl val: init .0239, 100 .0272, 200 .0263, 300 .0269, 400 .0243, 500 .0256, 600 .0248, 700 .0246, **800 .0238 (selected)**.
So the two benched models are NOT equal-step; the end-of-training C1 model was never benched (no last-step save).

### Bench (3 seeds, mean +- std over fit seeds; std is fit noise only, one training run each)
| shape | floor | v4_ptsG | v5_C1 | v5_C1ctrl | C1/floor | ptsG/floor |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| bunny | 0.0285 | 0.0464 +- 0.0007 | 0.0459 +- 0.0000 | 0.0469 +- 0.0007 | 1.61 | 1.63 |
| teapot | 0.0289 | 0.0435 +- 0.0003 | 0.0432 +- 0.0001 | 0.0437 +- 0.0012 | 1.49 | 1.50 |
| starfish3d | 0.0433 | 0.0438 +- 0.0004 | 0.0438 +- 0.0001 | 0.0449 +- 0.0002 | 1.01 | 1.01 |
| torus | 0.0527 | 0.0612 +- 0.0004 | 0.0633 +- 0.0028 | 0.0611 +- 0.0009 | 1.20 | 1.16 |
| helix | 0.0417 | 0.0455 +- 0.0003 | 0.0455 +- 0.0009 | 0.0476 +- 0.0011 | 1.09 | 1.09 |
| trefoil | 0.0369 | 0.0422 +- 0.0004 | 0.0424 +- 0.0006 | 0.0442 +- 0.0010 | 1.15 | 1.14 |
| mug | 0.0525 | 0.0547 +- 0.0008 | 0.0551 +- 0.0007 | 0.0547 +- 0.0002 | 1.05 | 1.04 |
| letterE | 0.0268 | 0.0374 +- 0.0005 | 0.0381 +- 0.0007 | 0.0367 +- 0.0012 | 1.42 | 1.39 |
| twoblobs | 0.0316 | 0.1327 +- 0.0040 | 0.1300 +- 0.0054 | 0.1336 +- 0.0013 | 4.12 | 4.20 |
| plate_hole | 0.0330 | 0.0362 +- 0.0006 | 0.0376 +- 0.0006 | 0.0363 +- 0.0006 | 1.14 | 1.10 |

| headline | v4_ptsG | v5_C1 | v5_C1ctrl |
| :--- | :---: | :---: | :---: |
| mean chamfer (all 10) | 0.0544 | 0.0545 | 0.0550 |
| mean chamfer / floor | 1.53 | 1.53 | 1.54 |
| mean outside fraction | 0.276 | 0.287 | 0.284 |
| mean regrow chamfer | 0.0546 | 0.0555 | 0.0499 (twoblobs regrow 0.084 +- 0.020, one-off; others ~same) |
| mean legacy | 0.0455 | 0.0448 | 0.0458 |

**Verdict: no measurable gain; null result.** Mean chamfer/floor is 1.53 / 1.53 / 1.54 -- all within noise
(per-shape fit std ~0.0005-0.003; training-run variance is unmeasured and likely larger). C1 vs control: C1 is
slightly better on helix/trefoil/starfish (~1-2 sigma, 0.002) and slightly worse on letterE/plate_hole/torus
(torus +0.0021 = 0.0633 +- 0.0028 vs 0.0611, noise); twoblobs is still ~4.1x for all three. The oracle-vs-fitted
mismatch does not seem to be what limits these shapes: the fitted-field validation got *worse* when training on
fitted fields for 300-600 steps (.0234 -> .0305) before recovering, so this recipe/lr is not helping on the fitted
pipeline. Caveats: (1) C1's selected ckpt is step 100 (almost ptsG itself), so this tests a 100-step fine-tune
with half fitted fields, not 800; (2) one training run each; (3) val is 12 shapes of the legacy weighted
chamfer, a noisy selector. A cleaner retest would save the last-step ckpt, or select by bench-style metric,
and use several training seeds. Not worth more compute until the real headroom items (twoblobs coverage, volume vs
surface) are attacked, since neither fitted nor oracle fields fix them.

## C2. Cell death (apoptosis) — negative result

**What changed.** `MitosisNCA(death_p, death_k, death_logit)` (default off; stored in the checkpoint config,
read by bench.load_models and train_3d flags `--death-p --death-k --death-logit`). In `step`: a cell dies
(alive, mass, pos, h -> 0) when the field occupancy at its own coordinate (`dna_stencil[...,0]`) stays below
`death_p` for `death_k` consecutive steps (per-cell counter in a non-persistent module buffer `_low`, reset by
init_embryo; counter is reset when a cell dies or is not alive). Never kills an embryo below 8 cells. Freed slots
are reusable by births in the same step (free slots are taken from the post-death alive). Optional learned death
head (`death_head`, Linear(hidden,1), zero weight, bias -2, absent from old checkpoints, so init-from loads
with strict=False and asserts that only death_head.* is missing): dies if sigmoid > 0.5; gradient is
straight-through on `mass` (value 1-dies, grad -d death_prob), alive stays a hard mask.
Count loss: left unchanged (target = 256 = slot cap). A dying cell lowers mass, so the loss only pushes
births (in-field parents) to refill; it does not push against the death rule itself. I did not change the
target to "cells that fit the field" (no cheap estimate; all configs saturate the 256 cap anyway).
Also added `--select-best/--no-select-best` to train_3d (see finding 1).

**Runs (Colab T4/L4, 800 steps, same flags as v4_ptsG + `--death-p 0.25 --death-k 6`, batch 12, seed 42, n=1 per config):**
```
python scripts/train_3d.py --init-from runs/v4_ptsG/model.pt --steps 800 --batch-size 12 --t-grow 45 --t-regrow 24 --lr 1e-4 \
 --fire-rate 1.0 --max-births-train 12 --dna-noise 0.08 --enc-lr-factor 0 --deep-supervision --saturation-weight 0.05 \
 --rotate-augment --surface-frac 0.25 --val-every 100 --sigma-near 0.22 --sigma-far 0.52 --repel-r 0.11 --chemotaxis 0.15 \
 --point-field --ot-weight 1.0 --val-steps 90 --bench-seeds 0 --run-name v5_C2 --death-p 0.25 --death-k 6 [--death-logit] [--no-select-best]
```
Bench locally on MPS: `scripts/bench.py --ckpt runs/<run>/model.pt --seeds 3` (runs/bench/v5_C2_infer.json,
v5_C2_last.json, v5_C2b_last.json).
- v5_C2 / v5_C2b (select-best, the default): validation never beat the initial weights (0.0217 / 0.0218), so
  the saved model.pt is **bit-identical to v4_ptsG** (verified tensor-by-tensor; C2b only adds the untrained
  death head). Its bench therefore measures "v4_ptsG + death rule at inference only": **v5_C2_infer**.
- v5_C2_last (hard rule) and v5_C2b_last (hard rule + learned logit): same runs repeated with `--no-select-best`
  (final step-800 weights).
Caveat for all comparisons: v5_C1ctrl (plain fine-tune, final weights?) is from another agent; it also shows val
worsening during fine-tuning (0.0263 at step 200 vs 0.0239 best), same pattern.

| run | chamfer/floor all (mean ± std over 3 fit seeds) | outside | regrow/floor | readme4 | ood |
|:--|:-:|:-:|:-:|:-:|:-:|
| v4_ptsG | 1.528 ± 0.019 | 0.276 | 1.535 | 1.33 | 1.66 |
| v5_C1ctrl (plain fine-tune) | 1.543 ± 0.003 | 0.284 | 1.384 | 1.34 | 1.68 |
| v5_C2_infer (v4 weights + death rule) | 1.527 ± 0.018 | 0.275 | 1.533 | 1.32 | 1.66 |
| v5_C2_last (trained, hard death) | 1.591 ± 0.007 | 0.282 | 1.586 | 1.37 | 1.74 |
| v5_C2b_last (trained, hard + learned logit) | 1.676 ± 0.008 | 0.277 | 1.665 | 1.48 | 1.81 |

per-shape chamfer/floor (outside fraction)
| shape | v4_ptsG | v5_C1ctrl | v5_C2_infer | v5_C2_last | v5_C2b_last |
|:--|:-:|:-:|:-:|:-:|:-:|
| bunny | 1.63 (0.80) | 1.65 (0.80) | 1.63 (0.80) | 1.66 (0.80) | 1.82 (0.83) |
| teapot | 1.50 (0.82) | 1.51 (0.81) | 1.50 (0.82) | 1.55 (0.85) | 1.65 (0.79) |
| starfish3d | 1.01 (0.04) | 1.04 (0.06) | 1.01 (0.04) | 1.08 (0.05) | 1.15 (0.04) |
| torus | 1.16 (0.02) | 1.16 (0.00) | 1.16 (0.02) | 1.21 (0.01) | 1.29 (0.01) |
| helix | 1.09 (0.11) | 1.14 (0.14) | 1.10 (0.12) | 1.14 (0.13) | 1.32 (0.10) |
| trefoil | 1.14 (0.17) | 1.20 (0.20) | 1.14 (0.17) | 1.23 (0.20) | 1.37 (0.21) |
| mug | 1.04 (0.04) | 1.04 (0.04) | 1.03 (0.03) | 1.06 (0.03) | 1.12 (0.04) |
| letterE | 1.39 (0.41) | 1.37 (0.40) | 1.39 (0.41) | 1.47 (0.44) | 1.50 (0.43) |
| twoblobs | 4.20 (0.22) | 4.23 (0.26) | 4.20 (0.22) | 4.30 (0.16) | 4.27 (0.13) |
| plate_hole | 1.10 (0.13) | 1.10 (0.13) | 1.10 (0.13) | 1.20 (0.15) | 1.28 (0.18) |

Seed std only reflects the fit; one training run per config, so training variance is unquantified.
Sanity (pointfield, 90 steps, v4 weights, death_p 0.2/0.4): letterE 6/21 deaths, torus 15/61, chamfer unchanged.

**Verdict: no gain; drop cell death as specified.**
1. Death rule alone (inference, no training) is a no-op: 1.527 vs 1.528, outside 0.275 vs 0.276 (noise). The
   off-shape cells are not sitting in low-occupancy field regions (fitted field is blurry, p stays above 0.25),
   so a occupancy-threshold rule almost never fires on them. Only a threshold near the field's 0.5 contour
   would, and that would also kill thin-limb cells.
2. Training with death is worse, not better: +0.063 (hard) and +0.148 (with learned logit) in chamfer/floor,
   far outside the 0.02 noise; outside fraction does not drop (0.282 / 0.277; letterE gets worse 0.44/0.43).
   twoblobs outside drops 0.22 -> 0.16/0.13 but its chamfer does not improve (4.30/4.27), i.e. cells just die
   in the gap. Part of the loss is generic fine-tune drift (C1ctrl +0.015 and the val curve rising for plain
   fine-tunes too), but C2 is clearly worse than the control (1.59 / 1.68 vs 1.54).
3. Process finding: with `--val-every` selection that includes the initial weights, a fine-tune that never
   beats the starting val returns the starting weights unchanged. Any "fine-tuned" checkpoint that scores
   exactly like v4_ptsG may be just that; check with a tensor diff, or use `--no-select-best`.
4. The outside-fraction headroom (letterE, helix, trefoil) seems to be the NCA's morphology (thin/curvy
   growth, bud distance), not missing apoptosis.

**Web (browser) mirror, only needed if death were ever shipped (not implemented):**
- web/src/lib/sim.ts: params struct near line 23-26 (add deathP, deathK); a per-cell counter buffer (extra f32
  per slot next to posIn/posOut alive in .w, or a new storage array); in the cell shader after the DNAField stencil
  probe (the p at own coord, near the chemotaxis block ~line 292) update counter and clear alive (.w=0, zero
  pos/h/mass) before the birth pass; the birth pass (~lines 338-375) already picks free slots by alive<0.5, so
  freed slots are reused; aliveCount (lines 634, 764, 803, 990, 1058) must subtract deaths (readback).
- Param plumbing: web/src/lib/sim.ts ~828-831 (manifest -> params) and web/src/lib/dna.ts line 13-14 manifest
  type (death_p, death_k), scripts/export_web.py lines 57-58 (write death_p/death_k from checkpoint meta).
- Learned head variant would additionally need death_head weights appended to the weights.bin layout and the
  export (scripts/export_web.py) plus the last-layer read in the cell shader.

## C3. Broader, on-the-fly training data (v5_C3*) — NEGATIVE: all variants worse than v4_ptsG

**What changed.** New `src/mitosis_nca/shapes3d_broad.py`: 5 generic randomised families, numpy only, ~5-10 ms/shape
(multi: 2-4 DISCONNECTED spheres/ellipsoids/boxes/capsules with random gaps 0.08-0.45; slab: thin plate or disc with
0-3 random holes, 0-2 edge notches, optional bend, random pose; shell: hollow primitive with random wall and opening;
tube: radius 0.07-0.15 along a Catmull-Rom spline through 4-6 iid-uniform control points, optional branch;
csg: union of 2-4 primitives minus 1-2). Volume targets or boundary-band (surface) targets (FPS of inside points that
have an outside neighbour within 0.035). train_3d.py flags (defaults reproduce old behaviour, same RNG stream):
`--broad-frac`, `--online-data` (fresh batch every step, background thread, own RNG), `--n-val-broad` (extra 12 broad
val shapes, own stream; half surface), `--bench-guard`, `--no-select-best`. `--surface-frac` now also applies to broad shapes.
Gen cost: 0.9 s per batch of 12 on the Colab VM CPU (0.3 s locally), fully hidden behind the 1.9 s/step (wait total 0.06 s / 800 steps).

**Why the bench stays honest.** No bench shape or generator is hand-coded: tubes use iid control points (no helix / knot),
plates use random rectangles/discs (no letter E, no fixed hole), multi uses random primitives and gaps (not the fixed
two spheres), shells have no handle. But "random family" is not the same as "no near-duplicate" (a generic multi-blob CAN
land on two spheres; a plate on a plate with a hole), so I measured it: `scripts/check_overlap.py` = PCA-aligned chamfer
(best of 8 sign flips) between each bench input and 1500 samples per family, in units of the bench shape's own noise
floor (distance to a fresh 256-pt redraw of itself). Nearest sample / floor, before any guard: plate_hole vs slab 1.03,
twoblobs vs multi 0.93, mug vs shell 0.82, torus vs OLD family 0.92 (pre-existing; family 2 contains full tori), helix vs
shell 0.94-1.12 (noisy), others 1.1-2.5. So yes, near-duplicates of twoblobs / plate_hole / mug are reachable. Fix:
`BenchGuard` (training-time rejection of any broad shape within 1.15x floor of ANY bench shape; rejected 20% of broad
draws in the runs: 1488/7303; per family: shell 55%, csg 31%, slab 9%, multi 7%, tube 0.3%). Old 5 families are NOT
guarded (keeps the control comparable; 9.7% of them are within 1.15x of some bench shape, e.g. torus, a pre-existing
leak that also holds for v4_ptsG). Caveat: this is a chamfer-proximity check, not a proof; a model could still learn
"thin plate with a hole" as a concept, which is the intended generalisation.

**Runs (Colab L4, 800 steps, from runs/v4_ptsG/model.pt, ~25 min each, seed 42).** Flags = v4_ptsG config (batch 12, t-grow 45,
lr 1e-4, fire-rate 1, max-births-train 12, dna-noise .08, enc-lr-factor 0, deep-supervision, saturation .05, rotate, val-every 100,
repel .11, chemotaxis .15, point-field, ot 1.0) plus the data flags below; `scripts/colab_job.sh start -s mnca-c3a -r <run> -i runs/v4_ptsG/model.pt -- python scripts/train_3d.py --run-name <run> --steps 800 <flags>`:
- v5_C3: `--broad-frac 0.6 --surface-frac 0.35 --online-data --n-val-broad 12 --bench-guard 1.15`; val-selected checkpoint.
- v5_C3last: same, `--no-select-best` (final step).
- v5_C3lowbroad: broad-frac 0.25, surface-frac 0.25 (ptsG value), last step. v5_C3lowlr: as C3last with lr 3e-5, last step.
- Planned v5_C3long (2000 steps, T4 session) was lost: the Colab runtime vanished after ~35 min (colab pruned it). Not rerun,
  since val/bench get WORSE with steps here (below).
Bench: `.venv/bin/python scripts/bench.py --ckpt runs/<run>/model.pt --seeds 3 --out runs/bench/<run>.json` locally on MPS.
(The end-of-training bench inside train_3d.py with --point-field uses the oracle PointCloudField, not the fit pipeline, so
its numbers, e.g. C3 twoblobs 2.2x, are not comparable to these.) Val-selection: the val set now includes 12 broad shapes, and the
saved C3 checkpoint is the step-100 state (val 0.0456 vs init 0.0460; later val 0.0525, 0.067, ... 0.0925), i.e. nearly the init.

chamfer / floor (mean ± std over 3 fit seeds; std is fit noise only, one training run each):
| shape | v4_ptsG | v5_C1ctrl | C3 (val-sel) | C3last | C3lowbroad | C3lowlr |
|:--|:-:|:-:|:-:|:-:|:-:|:-:|
| bunny | 1.63 ± 0.02 | 1.65 ± 0.03 | 1.72 ± 0.02 | 2.18 ± 0.03 | 1.75 ± 0.04 | 1.89 ± 0.07 |
| teapot | 1.50 ± 0.01 | 1.51 ± 0.04 | 1.60 ± 0.03 | 2.21 ± 0.04 | 1.63 ± 0.02 | 1.75 ± 0.01 |
| starfish3d | 1.01 ± 0.01 | 1.04 ± 0.00 | 1.02 ± 0.00 | 1.19 ± 0.01 | 1.08 ± 0.01 | 1.09 ± 0.01 |
| torus | 1.16 ± 0.01 | 1.16 ± 0.02 | 1.17 ± 0.00 | 1.36 ± 0.04 | 1.28 ± 0.01 | 1.30 ± 0.02 |
| helix | 1.09 ± 0.01 | 1.14 ± 0.03 | 1.15 ± 0.02 | 1.73 ± 0.15 | 1.11 ± 0.01 | 1.30 ± 0.05 |
| trefoil | 1.14 ± 0.01 | 1.20 ± 0.03 | 1.18 ± 0.00 | 1.53 ± 0.01 | 1.21 ± 0.02 | 1.29 ± 0.02 |
| mug | 1.04 ± 0.01 | 1.04 ± 0.00 | 1.09 ± 0.05 | 1.26 ± 0.05 | 1.12 ± 0.02 | 1.15 ± 0.03 |
| letterE | 1.39 ± 0.02 | 1.37 ± 0.04 | 1.42 ± 0.01 | 1.59 ± 0.02 | 1.65 ± 0.02 | 1.56 ± 0.05 |
| twoblobs | 4.20 ± 0.13 | 4.23 ± 0.04 | 4.26 ± 0.12 | 3.79 ± 0.05 | 4.38 ± 0.03 | 4.24 ± 0.18 |
| plate_hole | 1.10 ± 0.02 | 1.10 ± 0.02 | 1.12 ± 0.02 | 1.45 ± 0.01 | 1.35 ± 0.02 | 1.29 ± 0.02 |
| **mean all** | 1.528 ± 0.019 | 1.543 ± 0.003 | 1.573 ± 0.016 | 1.829 ± 0.014 | 1.657 ± 0.004 | 1.686 ± 0.009 |

| (mean over 10 shapes) | v4_ptsG | v5_C1ctrl | C3 | C3last | C3lowbroad | C3lowlr |
|:--|:-:|:-:|:-:|:-:|:-:|:-:|
| chamfer | 0.0544 | 0.0550 | 0.0559 | 0.0654 | 0.0588 | 0.0601 |
| outside fraction | 0.276 | 0.284 | 0.290 | 0.336 | 0.282 | 0.315 |
| regrow chamfer | 0.0546 | 0.0499 | 0.0564 | 0.0670 | 0.0588 | 0.0606 |

**Verdict: negative.** Broader data does not help the shipped-pipeline bench; every variant is at best level with v4_ptsG
and the more it trains on it the worse it gets (mean 1.53 -> 1.57 (near-init) -> 1.66-1.69 (low broad / low lr) -> 1.83).
- The one targeted gain: twoblobs 4.20 -> 3.79 only for C3last (outside rises 0.22 -> 0.42, i.e. more cells off-shape), and not
  in the gentler runs (4.2-4.4). Controls (ptsG 4.20, ctrl 4.23) are within 0.04, so 3.79 is real vs fit noise but costs +0.3 elsewhere.
- bunny/teapot (surface) did NOT improve with a larger surface fraction (1.63 -> 1.72/2.18 for C3/C3last); letterE and
  plate_hole (thin plates, the target of the slab family) got worse (1.39 -> 1.42-1.65; 1.10 -> 1.12-1.45).
- C3 (val-selected, ~init) differs from v4_ptsG by +0.045 mean chamfer/floor: about 2-3x the seed noise (0.02) but only 1
  training run each, and the plain control is +0.015, so call C3 "no gain, maybe slightly worse".
- Likely cause (hypothesis, not tested): training uses the oracle PointCloudField, so thin plates and disconnected blobs are
  "solved" by field following in training, while the browser pipeline sees a fitted DNAField that is blurry exactly there
  (see B3: fit0/fit100 fields are the failure). Broader data under the same train/test field mismatch mostly adds noise
  (training loss ch1 rises 0.03 -> 0.07-0.08 on the broad mix vs 0.025-0.045 for the control). C1 (train on fitted fields) is the
  prerequisite; retry broad data on top of C1.
- Infra works and is reusable: online generation is free (hidden), `--bench-guard` and `scripts/check_overlap.py` can stay.

## C5. More cells: grow 512 / 1024 instead of 256 (v5_C5_512, v5_C5_1024)

**What changed.** model.py: `MitosisNCA.length_scale` s (default 1.0 = bit-identical; verified bunny/torus/twoblobs
equal runs/bench/v4_ptsG.json). s multiplies every physical length (sigma_near/far, repel_r, field probe offset
0.14, bud distance 0.095, dpos 0.08, chemotaxis step) and divides the absolute-length network inputs (Hox coord
channels, local_coord), so the MLP sees the same numbers as at 256 cells. This is exactly "run the 256-cell
system in a frame stretched by 1/s". s = (256/N)^(1/3): 0.794 at 512, 0.630 at 1024. `rollout(checkpoint=True)`
recomputes each tick in backward (needed for 1024). shapes3d: relax distance scaled by s (unchanged at 256).
bench.py: `--max-cells N`, `--length-scale`, `--max-births`, `--sigma-near/-far`, `--repel-r`, `--regrow-steps`; noise floor is
N points drawn from the 8192-point reference (so floor shrinks with N); N=256 default is unchanged. Reported
chamfer is ABSOLUTE (comparable across N); chamfer/floor_N uses the N-point floor. train_3d.py: `--max-cells`
(targets have N points; encoder, point field and DNA loss still see a random 256-point subsample = browser input),
`--length-scale`, `--grad-checkpoint`; births per tick scale with N/256. New scripts/render_cells.py.

**Growth budget (torus, v4_ptsG, 90-tick-style rollout; births per tick b; all cells want to divide, so growth is
birth-limited and the pool always fills):** ticks to fill ~ N/b + ~6.
| N | b | ticks to full pool |
| :-: | :-: | :-: |
| 256 | 12 | ~30 |
| 512 | 24 (scaled) / 12 | ~30 / ~50 |
| 1024 | 48 (scaled) / 24 / 12 | ~30 / ~50 / ~100 |
At the browser's 12 ticks/s the shipped 90 ticks (7.5 s) is plenty with scaled births (full at ~2.5 s). With b=12
fixed, 1024 needs ~100 ticks (8.5 s). Cost per tick is O(N^2) (1024: 16x the pair work of 256). Physics
length scale makes spreading 1/s slower, but 90 -> 113/143/200 steps changed nothing zero-shot (0.0565/0.0628/0.0626
vs 0.0568/0.0635 at 90): not step-limited. Used 90 grow + 36 regrow ticks, b = 12N/256, everywhere.

**Zero-shot** (v4_ptsG weights, scaled constants, no training): `.venv/bin/python scripts/bench.py --max-cells {512,1024} --out runs/bench/v5_C5_zs{N}.json`.

**Fine-tune commands** (both from runs/v4_ptsG/model.pt with ptsG's flags: `--init-from runs/v4_ptsG/model.pt --lr 1e-4 --t-grow 45 --t-regrow 24 --fire-rate 1.0 --max-births-train 12 --dna-noise .08 --enc-lr-factor 0 --deep-supervision --saturation-weight .05 --rotate-augment --surface-frac .25 --point-field --ot-weight 1.0 --sigma-near .22 --sigma-far .52 --repel-r .11 --chemotaxis .15 --seed 42 --val-steps 90 --bench-seeds 0`; note `--lr 1e-4` from ptsG;
a duplicated `--lr 2e-4` I put in front of 512 was overridden by it, so both runs used lr 1e-4):
- 512: `.venv/bin/python scripts/train_3d.py --run-name v5_C5_512 --max-cells 512 --batch-size 6 --steps 600 --val-every 150 ...`
  2784 s (4.6 s/step while sharing the GPU with the 1024 run; ~2.5-3 s/step alone), val (legacy chamfer, 512 targets):
  init .0311, 150 **.0236 (selected)**, 300 .0282, 450 .0295, 600 .0404 (training loss rose after ~step 450).
- 1024: `... --run-name v5_C5_1024 --max-cells 1024 --batch-size 4 --grad-checkpoint --steps 300 --val-every 100 --n-val 8 ...`
  3499 s (~8.6 s/step alone, ~14 s shared). val: init .0623, 100 .0575, 200 .0585, 300 **.0504 (selected, last step)**.
  Still improving at the end: undertrained, budget-limited. Colab was not used (allocation refused: 4 other sessions active).
Memory: batch 12 at 512 and batch 4 at 1024 (with checkpointing) fit on MPS; s/step measured above.

### Bench (3 seeds, abs chamfer mean +- fit-noise std; floors are N-point floors, ctrl = v5_C1ctrl)
| shape | floor256 | floor512 | floor1024 | ptsG@256 | zs@512 | ft@512 | zs@1024 | ft@1024 | ctrl@256 |
|:--|:-:|:-:|:-:|:-:|:-:|:-:|:-:|:-:|:-:|
| bunny | 0.0285 | 0.0213 | 0.0163 | 0.0464 ± 0.0007 | 0.0459 ± 0.0020 | 0.0432 ± 0.0012 | 0.0545 ± 0.0027 | 0.0463 ± 0.0019 | 0.0469 ± 0.0007 |
| teapot | 0.0289 | 0.0216 | 0.0163 | 0.0435 ± 0.0003 | 0.0430 ± 0.0006 | 0.0402 ± 0.0007 | 0.0558 ± 0.0007 | 0.0478 ± 0.0012 | 0.0437 ± 0.0012 |
| starfish3d | 0.0433 | 0.0360 | 0.0306 | 0.0438 ± 0.0004 | 0.0445 ± 0.0005 | 0.0423 ± 0.0004 | 0.0565 ± 0.0003 | 0.0409 ± 0.0007 | 0.0449 ± 0.0002 |
| torus | 0.0527 | 0.0441 | 0.0377 | 0.0612 ± 0.0004 | 0.0716 ± 0.0002 | 0.0711 ± 0.0005 | 0.0965 ± 0.0009 | 0.0784 ± 0.0025 | 0.0611 ± 0.0009 |
| helix | 0.0417 | 0.0345 | 0.0293 | 0.0455 ± 0.0003 | 0.0522 ± 0.0012 | 0.0519 ± 0.0006 | 0.0669 ± 0.0024 | 0.0668 ± 0.0008 | 0.0476 ± 0.0011 |
| trefoil | 0.0369 | 0.0306 | 0.0260 | 0.0422 ± 0.0004 | 0.0448 ± 0.0005 | 0.0436 ± 0.0004 | 0.0653 ± 0.0019 | 0.0469 ± 0.0006 | 0.0442 ± 0.0010 |
| mug | 0.0525 | 0.0432 | 0.0365 | 0.0547 ± 0.0008 | 0.0588 ± 0.0011 | 0.0539 ± 0.0011 | 0.0738 ± 0.0034 | 0.0620 ± 0.0016 | 0.0547 ± 0.0002 |
| letterE | 0.0268 | 0.0224 | 0.0189 | 0.0374 ± 0.0005 | 0.0418 ± 0.0009 | 0.0401 ± 0.0008 | 0.0538 ± 0.0010 | 0.0436 ± 0.0006 | 0.0367 ± 0.0012 |
| twoblobs | 0.0316 | 0.0265 | 0.0225 | 0.1327 ± 0.0040 | 0.1251 ± 0.0014 | 0.1289 ± 0.0013 | 0.0570 ± 0.0006 | 0.1029 ± 0.0279 | 0.1336 ± 0.0013 |
| plate_hole | 0.0330 | 0.0274 | 0.0232 | 0.0362 ± 0.0006 | 0.0405 ± 0.0001 | 0.0359 ± 0.0004 | 0.0553 ± 0.0005 | 0.0380 ± 0.0003 | 0.0363 ± 0.0006 |
| **mean all** | 0.0376 | 0.0308 | 0.0257 | 0.0544 | 0.0568 | 0.0551 | 0.0635 | 0.0574 | 0.0550 |
| **mean readme4** | 0.0384 | 0.0308 | 0.0252 | 0.0487 | 0.0513 | 0.0492 | 0.0658 | 0.0533 | 0.0491 |
| **mean ood** | 0.0371 | 0.0308 | 0.0261 | 0.0581 | 0.0606 | 0.0591 | 0.0620 | 0.0600 | 0.0588 |

| headline (mean of 10) | ptsG@256 | zs@512 | ft@512 | zs@1024 | ft@1024 | ctrl@256 |
|:--|:-:|:-:|:-:|:-:|:-:|:-:|
| abs chamfer | 0.0544 | 0.0568 | 0.0551 | 0.0635 | 0.0574 | 0.0550 |
| chamfer / floor_N | 1.53 | 1.94 | 1.88 | 2.57 | 2.35 | 1.54 |
| outside frac | 0.2758 | 0.3243 | 0.3212 | 0.3978 | 0.4016 | 0.2840 |
| regrow chamfer | 0.0546 | 0.0563 | 0.0542 | 0.0627 | 0.0575 | 0.0499 |
| c2r | 0.0257 | 0.0309 | 0.0311 | 0.0399 | 0.0406 | 0.0264 |
| r2c | 0.0830 | 0.0828 | 0.0792 | 0.0872 | 0.0741 | 0.0836 |

Mean abs chamfer excluding twoblobs (9 shapes): ptsG 0.0456, zs512 0.0493, ft512 0.0469, zs1024 0.0642,
ft1024 0.0523, ctrl 0.0462.

**Verdict: more cells do NOT help with the current training; null/negative result.**
- Absolute chamfer (what the user sees) at 256 is 0.0544 (ctrl 0.0550); 512 fine-tuned 0.0551 (same within noise;
  zero-shot 0.0568); 1024 fine-tuned 0.0574 (zero-shot 0.0635). Relative to the lower floor_N the models get worse
  (1.53 -> 1.88 -> 2.35x). The cause is accuracy, not coverage: c2r (cells off the shape) rises 0.0257 -> 0.031 -> 0.041
  and outside-fraction 0.28 -> 0.32 -> 0.40, while r2c (coverage) improves slightly at 1024 (0.083 -> 0.074).
- ft512 vs ptsG per shape (fit std ~0.001): better on bunny 0.0464->0.0432, teapot 0.0435->0.0402, starfish 0.0438->0.0423,
  plate_hole/mug equal (noise); worse on torus 0.061->0.071, helix 0.0455->0.0519, letterE 0.0374->0.0401, trefoil.
- twoblobs improves only at 1024 (0.133 -> 0.103 +- 0.028 fine-tuned; 0.057 zero-shot, a one-run lead that fine-tuning
  lost): unexplained. Zero-shot 1024 is the only thing that fixes it and fine-tuning destroys it.
- Renders (docs/media/v5/cells_{512,1024}_{bunny,torus,helix,letterE}.png, LOOKED AT): more cells are denser but
  NOT better shaped. The torus and letterE keep a stranded cluster of cells at the origin seed (inside the hole /
  gap), the E is a lumpy blob with ragged limbs at 1024, the helix is thicker/fuzzier. The 256 version is cleaner.
  The origin seed falls outside these shapes; at smaller step size the seed's offspring escape more slowly and the
  field (a 256-point-fit with 0.095 resolution) gives no gradient to pull cells out of hole centres.
- Caveats: one training run per N, 300-600 steps, val-selected (512 = step 150), no multi-seed training variance;
  lr 1e-4 (not tuned); the field, encoder and DNA loss still only see 256 input points, and the point-field radius
  (0.095) is a 256-point resolution, so the field itself, not the cell count, is probably the limit. Floor_N drop
  (0.038 -> 0.031 -> 0.026) is an upper bound on what N can buy.
- Next if pursued: seed inside the shape / delete cells outside it, a field with N-scaled radius, longer fine-tune
  with lower lr, and an N-aware bench input (denser than 256 browser input).

### What web/src would need for N cells (NOT implemented)
1. sim.ts: `N_SLOTS` 256 -> N (buffers, dispatch ceil(N/64), `used` array, flash/pos/h buffers scale automatically);
   `NUM_LINK_PAIRS` = N(N-1)/2 (1024: 523k instances, most are culled by the 0.25 distance test in the vertex
   shader; use a neighbour list or scale the cutoff to 0.25*s instead of drawing all pairs).
2. Birth kernel (workgroupSize 1, loops `maxBirths * N_SLOTS`): set `maxBirths: 12` -> round(12*N/256) (writeUniforms,
   sim.ts ~line 827); it is a single thread, 48*1024 iterations per tick is fine but should be parallel-reduced if N grows.
3. Constants that must take the scale s = (256/N)^(1/3) (add `lengthScale` to the uniform params and to
   `manifest`/export_web.py from the checkpoint config): sigmaNear, sigmaFar, repelR (can be pre-multiplied in the
   manifest), the probe offset `pd = 0.14` (line 240) -> 0.14*s, `0.08 * tanh` dpos (lines 283-285) -> 0.08*s,
   chemotaxis `chemoK` (line 295) -> s*chemoK, bud offset `0.095` (line 359) -> 0.095*s. `0.28 * fRep` and the soft wall
   (1.2) are unchanged (fRep already scales via repelR).
4. Network inputs with absolute length: simplest is to store the Hox coord channels h[0..2] in the stretched frame
   (coord/s) in hIn/hOut; then z[0..2], their means and gradients (z[16..], z[48..]...) and localCoord (z[146..148])
   are already perceived correctly. Multiply localCoord by s before every `evalDnaProbe` (field frame), and when
   adding step displacement or the bud offset to the stored coord divide by s. (Alternative: keep the field frame and
   divide at the 3 perception reads.) Needs a checkpoint trained or tested at that N (zero-shot is worse, above).
5. Genome fit / shapes.ts stay at 256 input points (TARGET_PTS, N_QUERY), `Cells ... /256` text in App.svelte
   (lines 226, 232) and the survivors/aliveCount loops use N_SLOTS. Step budget: 12 ticks/s * 90 ticks stays fine with
   scaled births; per tick GPU cost is ~(N/256)^2 (16x at 1024).

## C5b. 1024 cells trained properly (v5_C5_1024long origin seed; v5_C5_1024seed / seed2 seed inside the shape)

**What changed.** train_3d.py: `--lr-min` (cosine to an absolute floor, all param groups scaled together; the old
scheduler had eta_min=1e-4, which made the C5 "lr 1e-4" a constant), `--no-select-best` (model.pt = last step;
best-val state always saved as best.pt), `--save-every N` (ckpt_step<N>/model.pt), `--seed-inside` (embryo seeded at the
input point nearest the centroid in train AND val; bench uses `--seed-mode centroid`). render_cells.py: `--seed-mode`,
`--file-tag`. Defaults unchanged.

**Runs** (all: ptsG flags, N=1024, batch 4, grad-checkpoint, lr 3e-4 -> 3e-5 cosine, val-every 100 on 8 shapes, seed 42):
- v5_C5_1024long (local MPS, 5100 s, 8.5 s/step): init runs/v5_C5_1024/model.pt, 600 steps, origin seed.
  `train_3d.py --run-name v5_C5_1024long --steps 600 --init-from runs/v5_C5_1024/model.pt --max-cells 1024 --batch-size 4 --grad-checkpoint --lr 3e-4 --lr-min 3e-5 --no-select-best --save-every 100 --val-every 100 --n-val 8 <ptsG flags as C5>`
- v5_C5_1024seed (Colab L4, 2108 s, 3.4 s/step): same + `--seed-inside`, 600 steps, same init.
- v5_C5_1024seed2 (Colab L4, ~2800 s): continue from v5_C5_1024seed/model.pt, 800 steps, same flags (lr restarts at 3e-4).
Bench: `bench.py --ckpt <ckpt> --max-cells 1024 [--seed-mode centroid]` (3 seeds, MPS). Val (legacy chamfer, noisy, 8 shapes) for
long: init .0504, 100 **.0376**, 200 .0391, 300 .0454, 400 .0461, 500 .0513, 600 .0499 (got worse); seed: init .0522, 100 .0628,
200 .0448, 300 .0455, 400 .0402, 500 .0375, 600 .0369; seed2: .0525 .. .0476 (never below its init .0369).

**Mean abs chamfer (10 shapes) per saved checkpoint** (ptsG@256 0.0544, ctrl@256 0.0550, C5 ft@1024 0.0574):
| ckpt | step100 | 200 | 300 | 400 | 500 | 600 | 700 | 800 |
|:--|:-:|:-:|:-:|:-:|:-:|:-:|:-:|:-:|
| long (origin) | 0.0534 | 0.0519 | 0.0529 | 0.0541 | 0.0556 | 0.0532 | | |
| seed (centroid) | 0.0611 | 0.0549 | 0.0557 | 0.0524 | 0.0491 | 0.0487 | | |
| seed2 (centroid) | 0.0489 | 0.0470 | 0.0470 | **0.0462** | 0.0491 | 0.0490 | 0.0501 | 0.0497 |
(run-to-run / checkpoint-to-checkpoint jitter is ~0.002-0.003; picking seed2 step400 is picking the best of 8 on the
test bench, so treat 0.0462 as optimistic; seed2 final 0.0497 is the unselected number.)

### Per-shape (abs chamfer, mean ± fit-noise std, 3 seeds)
| shape | ptsG | ctrl | ft1024 | longF | s2_400 | s2F |
|:--|:-:|:-:|:-:|:-:|:-:|:-:|
| bunny | 0.0464±0.0007 | 0.0469±0.0007 | 0.0463±0.0019 | 0.0455±0.0016 | 0.0420±0.0009 | 0.0439±0.0007 |
| teapot | 0.0435±0.0003 | 0.0437±0.0012 | 0.0478±0.0012 | 0.0488±0.0005 | 0.0431±0.0018 | 0.0444±0.0014 |
| starfish3d | 0.0438±0.0004 | 0.0449±0.0002 | 0.0409±0.0007 | 0.0413±0.0007 | 0.0381±0.0002 | 0.0408±0.0006 |
| torus | 0.0612±0.0004 | 0.0611±0.0009 | 0.0784±0.0025 | 0.0827±0.0021 | 0.0685±0.0008 | 0.0738±0.0007 |
| helix | 0.0455±0.0003 | 0.0476±0.0011 | 0.0668±0.0008 | 0.0640±0.0010 | 0.0522±0.0025 | 0.0562±0.0016 |
| trefoil | 0.0422±0.0004 | 0.0442±0.0010 | 0.0469±0.0006 | 0.0478±0.0005 | 0.0473±0.0005 | 0.0498±0.0006 |
| mug | 0.0547±0.0008 | 0.0547±0.0002 | 0.0620±0.0016 | 0.0605±0.0019 | 0.0498±0.0019 | 0.0509±0.0017 |
| letterE | 0.0374±0.0005 | 0.0367±0.0012 | 0.0436±0.0006 | 0.0425±0.0006 | 0.0444±0.0011 | 0.0475±0.0014 |
| twoblobs | 0.1327±0.0040 | 0.1336±0.0013 | 0.1029±0.0279 | 0.0580±0.0120 | 0.0435±0.0019 | 0.0525±0.0022 |
| plate_hole | 0.0362±0.0006 | 0.0363±0.0006 | 0.0380±0.0003 | 0.0412±0.0004 | 0.0326±0.0004 | 0.0368±0.0004 |
| **mean abs** | 0.0544 | 0.0550 | 0.0574 | 0.0532 | 0.0462 | 0.0497 |
| chamfer/floor_N | 1.53 | 1.54 | 2.35 | 2.16 | 1.89 | 2.04 |
| outside | 0.276 | 0.284 | 0.402 | 0.406 | 0.430 | 0.417 |
| regrow | 0.0546 | 0.0499 | 0.0575 | 0.0563 | 0.0466 | 0.0495 |
| mean excl twoblobs | 0.0456 | 0.0462 | 0.0523 | 0.0527 | 0.0464 | 0.0493 |

Other headlines: long@600 c2r 0.0408 r2c 0.0657; seed2@400 c2r 0.0392 r2c 0.0531 (cells off-shape still high, coverage better).
Controls: v5_C1ctrl (256, plain fine-tune) is 0.0550, i.e. the same as ptsG.

**Verdict.** 1024 cells are measurably better than 256 in mean absolute chamfer only when seeded inside the shape
(0.0462-0.0497 vs 0.0544, ctrl 0.0550), and that gain is almost all twoblobs (0.133 -> 0.044-0.053, the seed sits in one
blob and the other is reached: a real fix, visible in the render). Excluding twoblobs the 9-shape mean is 0.0464 (seed2@400) /
0.0493 (seed2 final) vs 0.0456 (ptsG@256): NOT better, within a few noise units, and worse on torus (0.061 -> 0.069-0.074),
helix (0.0455 -> 0.052-0.056), letterE, trefoil; better on bunny/mug/plate_hole/starfish (0.004-0.005, ~5-10 fit-sigma, but a
single training run each). Origin-seed 1024 long training does not beat 256 (0.0532 final, 0.0519 best; noise-level
vs 0.0544; better twoblobs 0.058 +- 0.012 is unstable: 0.103 +- 0.028 earlier). Longer / higher-lr training does not
converge: the origin run's val got worse after step 100 and every run bounces by +-0.003. Outside fraction is 0.40-0.43 vs
0.28 at 256 and chamfer/floor_1024 is 1.9-2.2 vs 1.53: the model is not close to the 1024-point floor (0.0257).
Renders (docs/media/v5/cells_1024_seed2_{bunny,torus,helix,letterE,twoblobs}.png, seed2 step400, LOOKED AT): twoblobs is clearly
better than 256 (two separate blobs); bunny is denser but still an ellipsoid blob (no ears); the stranded cluster is NOT
fixed by seeding at the centroid: a clump remains in the torus hole and helix axis and a detached cluster sits in the E's
gap, so it is not a seed-position artefact; the E and helix are lumpier/ragged versus the cleaner 256 render. So: visually
not better than 256 apart from twoblobs. Seeding inside the shape (+ train on it) is the one thing that helped; the
cell count itself still isn't buying quality (the field radius / 256-point input is the likelier limit, as noted in C5).
Caveats: single training run each, test-bench checkpoint picking noted above, lr schedule restarts in seed2.

## C6. Long-range attraction (eval-only on v4_ptsG), branch exp/v5-c6-long-range-chemotaxis

**What changed:** src/mitosis_nca/model.py, two opt-in terms (default 0 = off, identical numerics; stored in
checkpoint config via train_3d.py flags --lr-chemo/--fill-attract/--fill-rho, bench.py reads them):
- (a) `lr_chemo`: multi-scale chemotaxis, same (f(+R)-f(-R))*(1-f0) stencil at R = 0.3, 0.6 (12 extra field evals/cell).
- (b) `fill_attract`: each step sample `fill_k` uniform points in [-1,1]^3, weight_k = relu(field occupancy_k - min(1,
  cell density_k / fill_rho)) (density = sum of Gaussians, sigma 0.12, over living cells), every cell drifts by
  fill_attract * mean_k(weight_k * unit vector to point k). Optional `fill_gate` scales by (1 - own occupancy).
bench.py flags: --lr-chemo --fill-attract --fill-rho --fill-k --fill-gate (applied at inference; recorded in opts).
No training, no Colab used. Checkpoint runs/v4_ptsG/model.pt, bench 3 seeds, MPS, files runs/bench/v5_C6_*.json.
Base reproduces the v4_ptsG baseline exactly (1.528).

Commands: `.venv/bin/python scripts/bench.py --seeds 3 [--lr-chemo X | --fill-attract X --fill-rho R --fill-k K] --out runs/bench/v5_C6_<cfg>.json`

### chamfer/floor per shape (3 seeds; fill rows use K=128 except f02/f05/f15 with K=32)
| cfg | mean | outside | regrow | bunny | teapot | starfish | torus | helix | trefoil | mug | letterE | twoblobs | plate_hole |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| base (v4_ptsG) | 1.528 | 0.276 | 0.0546 | 1.63 | 1.50 | 1.01 | 1.16 | 1.09 | 1.14 | 1.04 | 1.39 | 4.20 | 1.10 |
| (a) lr_chemo 0.05 | 1.581 | 0.279 | 0.0562 | 1.68 | 1.55 | 1.02 | 1.20 | 1.11 | 1.26 | 1.11 | 1.45 | 4.32 | 1.12 |
| (a) lr_chemo 0.15 | 1.654 | 0.299 | 0.0620 | 1.82 | 1.70 | 1.04 | 1.27 | 1.53 | 1.64 | 1.32 | 1.51 | 3.54 | 1.17 |
| (a) lr_chemo 0.40 | 2.084 | 0.322 | 0.0755 | 2.36 | 2.08 | 1.11 | 1.49 | 2.19 | 2.84 | 1.76 | 1.58 | 4.14 | 1.29 |
| (b) K32 s0.02 | 1.531 | 0.280 | 0.0547 | 1.63 | 1.51 | 1.01 | 1.16 | 1.10 | 1.14 | 1.04 | 1.41 | 4.21 | 1.10 |
| (b) K32 s0.05 | 1.529 | 0.278 | 0.0546 | 1.62 | 1.51 | 1.01 | 1.16 | 1.10 | 1.15 | 1.04 | 1.41 | 4.18 | 1.11 |
| (b) K32 s0.15 | 1.521 | 0.283 | 0.0547 | 1.62 | 1.50 | 1.01 | 1.16 | 1.12 | 1.15 | 1.04 | 1.41 | 4.09 | 1.09 |
| (b) K128 s1 rho3 | 1.403 | 0.292 | 0.0544 | 1.62 | 1.51 | 1.00 | 1.18 | 1.08 | 1.15 | 1.10 | 1.43 | 2.84 | 1.11 |
| (b) K128 s1.5 rho3 | 1.315 | 0.291 | 0.0494 | 1.63 | 1.50 | 1.01 | 1.21 | 1.10 | 1.16 | 1.10 | 1.42 | 1.91 | 1.11 |
| **(b) K128 s1.5 rho1.5** | **1.309** | 0.293 | 0.0499 | 1.63 | 1.50 | 1.01 | 1.16 | 1.08 | 1.16 | 1.08 | 1.41 | 1.96 | 1.10 |
| (b) K128 s3 rho1.5 | 1.274 | 0.290 | 0.0463 | 1.61 | 1.51 | 1.01 | 1.18 | 1.09 | 1.17 | 1.15 | 1.40 | 1.50 | 1.11 |
| (b) K128 s3 rho0.75 | 1.278 | 0.286 | 0.0464 | 1.63 | 1.51 | 1.02 | 1.19 | 1.07 | 1.16 | 1.17 | 1.40 | 1.53 | 1.11 |

(Config names in the json files: v5_C6_{base,lr05,lr15,lr40,f02,f05,f15}, v5_C6_fk128_{s1_r3,s1.5_r3,s1.5_r1.5,s3_r1.5,s3_r0.75}.)
Per-shape seed std is ~0.0005-0.001 chamfer (0.02-0.03 in x-floor units); twoblobs under fill has a large std
(0.003-0.01 chamfer, up to 0.024 over 8 seeds) because only a handful of cells reach blob 2. Floors/others in earlier tables.
Gate variant (fill_gate 1, s3/s6 rho1.5, 2 seeds, 5 shapes): no better; mug 1.10-1.15, twoblobs 3.91 at s3, 1.56 at s6.
8-seed recheck of the recommended config (mug/trefoil/torus/twoblobs/helix), base -> fill K128 s1.5 rho1.5:
mug 0.0548+-0.0010 -> 0.0571+-0.0013 (+4%, ~2 sigma, small but real), trefoil 0.0425 -> 0.0433 (+0.0008, ~1 sigma, noise),
torus 0.0617 -> 0.0628 (+-0.0027, noise), helix 0.0451 -> 0.0450, twoblobs 0.1344+-0.0041 -> 0.0678+-0.0240 (4.26x -> 2.15x).

Render: docs/media/v5/twoblobs_fill_attract.png (seed 0: base 0.127 / fill s1.5 0.058 / fill s3 0.044). The gain is only a
handful of cells (2-8 of 256) that reach the second blob, enough to cut the target->cell (r2c 0.225 -> 0.07-0.09) term;
the blob stays mostly empty and the first blob is slightly shifted toward it.

**Verdict:** (a) multi-scale chemotaxis **fails**: every shape gets worse (lr 0.05: +3.5% mean; 0.15 / 0.4 much worse),
twoblobs barely moves (the extra probes also pull cells off the shapes). (b) attraction to under-filled tissue **works as
an eval-only change**: mean chamfer/floor 1.528 -> 1.31 (s1.5, rho 1.5), 1.27 at s3 (twoblobs 4.2x -> 1.5-2.0x),
bunny/teapot/starfish/helix/plate_hole/letterE unchanged within noise, regrow mean 0.0546 -> 0.0499 (0.0463 at s3), outside
fraction +0.017. Costs: mug +4% at s1.5 (+10-13% at s3), torus/trefoil +~1-3%, so s3 breaks "no shape hurt"; recommended
config K128 s1.5 rho1.5 hurts only mug by ~2 sigma. K=32 does nothing (too few points land in blob 2: the second blob is ~2.6% of the box).
Not tried: fine-tune with the term on (no config was "close"; the eval-only mean already moved 14%, and a fine-tune might also
remove the mug regression, worth one Colab run next). Control v5_C1ctrl exists (1.54), same as v4_ptsG within noise.
**Browser cost:** (a) 12 more DNAField MLP evals per cell per step (3x the 7 existing stencil evals), a drop-in to sim.ts;
(b) K=128 field evals per step (shared by all cells: about as costly as 18 cells' stencils) plus a K x N density pass
(a reduction over cells: separate compute pass writing K weights) and N x K read in the cell pass, plus a per-step PRNG for the
points; cheap in total but needs a new WGSL pass and a cell-count-independent random source; also nondeterministic unless seeded.

## C6b. Fine-tune with fill_attract ON (v4_ptsG init), branch exp/v5-c6-long-range-chemotaxis

**What changed:** scripts/train_3d.py: new config fields `fill_k` (32), `fill_gate` (0.0), `save_every` (saves current, not
best-val, weights to model_step<N>.pt). fill_k/fill_gate are passed to MitosisNCA for rollouts (same physics as eval)
and stored in the checkpoint config (bench.load_models already reads them). Best-val selection returned step 100 (almost the
init, max |dW| 0.004) in both runs, so model.pt is NOT used; all numbers are from the step checkpoints.
Two Colab runs (L4 / T4), 600 steps, v4_ptsG recipe (batch 12, lr 1e-4, t_grow 45, fire 1.0, deep-sup, rotate, surface 0.25,
point-field, OT 1.0, dna-noise 0.08, enc-lr-factor 0, repel 0.11, chemotaxis 0.15), plus fill K=128, rho 1.5:
`python scripts/train_3d.py --init-from runs/v4_ptsG/model.pt --steps 600 --batch-size 12 --lr 1e-4 --t-grow 45 --t-regrow 24 --fire-rate 1.0 --max-births-train 12 --dna-noise 0.08 --enc-lr-factor 0.0 --deep-supervision --saturation-weight 0.05 --rotate-augment --surface-frac 0.25 --val-every 100 --repel-r 0.11 --chemotaxis 0.15 --point-field --ot-weight 1.0 --val-steps 90 --bench-seeds 0 --save-every 150 --fill-k 128 --fill-rho 1.5 --fill-attract {1.5|3.0} --run-name v5_C6ft{15|30}` via scripts/colab_job.sh (sessions stopped).
Bench: `.venv/bin/python scripts/bench.py --ckpt runs/<run>/model_step<N>.pt --seeds 3 --out runs/bench/<run>_s<N>.json` (MPS; fill
physics read from the checkpoint config). Control column v5_C1ctrl = another agent's plain fine-tune (selected ckpt).

### chamfer/floor, 3 seeds
| cfg | mean | outside | regrow | bunny | teapot | starfish | torus | helix | trefoil | mug | letterE | twoblobs | plate_hole |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| v4_ptsG | 1.528 | 0.276 | 0.0546 | 1.63 | 1.50 | 1.01 | 1.16 | 1.09 | 1.14 | 1.04 | 1.39 | 4.20 | 1.10 |
| v5_C1ctrl (plain ft) | 1.543 | 0.284 | 0.0499 | 1.65 | 1.51 | 1.04 | 1.16 | 1.14 | 1.20 | 1.04 | 1.37 | 4.23 | 1.10 |
| eval-only fill s1.5 | 1.309 | 0.293 | 0.0499 | 1.63 | 1.50 | 1.01 | 1.16 | 1.08 | 1.16 | 1.08 | 1.41 | 1.96 | 1.10 |
| eval-only fill s3 | 1.274 | 0.290 | 0.0463 | 1.61 | 1.51 | 1.01 | 1.18 | 1.09 | 1.17 | 1.15 | 1.40 | 1.50 | 1.11 |
| ft15 step150 | 1.308 | 0.298 | 0.0480 | 1.64 | 1.49 | 1.02 | 1.18 | 1.11 | 1.17 | 1.05 | 1.44 | 1.88 | 1.11 |
| ft15 step300 | 1.431 | 0.301 | 0.0520 | 1.70 | 1.49 | 1.06 | 1.24 | 1.12 | 1.20 | 1.06 | 1.50 | 2.75 | 1.19 |
| ft15 step450 | 1.397 | 0.304 | 0.0495 | 1.73 | 1.52 | 1.09 | 1.29 | 1.14 | 1.20 | 1.05 | 1.49 | 2.26 | 1.19 |
| ft15 step600 | 1.357 | 0.315 | 0.0521 | 1.76 | 1.52 | 1.07 | 1.24 | 1.14 | 1.21 | 1.02 | 1.54 | 1.91 | 1.16 |
| ft30 step150 | 1.302 | 0.296 | 0.0467 | 1.65 | 1.49 | 1.03 | 1.19 | 1.10 | 1.19 | 1.19 | 1.36 | 1.71 | 1.11 |
| ft30 step300 | 1.299 | 0.291 | 0.0470 | 1.72 | 1.52 | 1.06 | 1.16 | 1.14 | 1.17 | 1.19 | 1.35 | 1.60 | 1.08 |
| ft30 step450 | 1.301 | 0.291 | 0.0468 | 1.68 | 1.56 | 1.03 | 1.19 | 1.13 | 1.15 | 1.19 | 1.41 | 1.63 | 1.05 |
| ft30 step600 | 1.292 | 0.293 | 0.0466 | 1.67 | 1.55 | 1.03 | 1.18 | 1.12 | 1.15 | 1.19 | 1.37 | 1.58 | 1.08 |

### 8 seeds (runs/bench/v5_C6{ctl8,eval15_8,ft15_s150_8,ft30_s600_8}.json)
| cfg | mean | outside | regrow | mug | letterE | twoblobs | torus | trefoil | bunny |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| v4_ptsG | 1.537 | 0.275 | 0.0548 | 1.04+-0.02 | 1.41+-0.03 | 4.26+-0.13 | 1.17+-0.01 | 1.15+-0.02 | 1.65+-0.03 |
| eval-only fill s1.5 | 1.335 | 0.289 | 0.0512 | 1.09+-0.03 | 1.42+-0.03 | 2.15+-0.76 | 1.19+-0.05 | 1.17+-0.02 | 1.64+-0.03 |
| ft15 step150 | 1.317 | 0.297 | 0.0511 | 1.05+-0.03 | 1.45+-0.03 | 1.92+-0.18 | 1.20+-0.04 | 1.18+-0.02 | 1.65+-0.02 |
| ft30 step600 | 1.296 | 0.290 | 0.0467 | 1.19+-0.02 | 1.38+-0.04 | 1.58+-0.09 | 1.21+-0.03 | 1.16+-0.02 | 1.67+-0.02 |

**Verdict: no real gain from fine-tuning.** (1) Fine-tune at strength 1.5 does not beat eval-only: step150 equals it
(1.308 vs 1.309), later steps get worse (step300 1.43) as torus/letterE/plate_hole/bunny degrade; val chamfer also rose
0.0206 -> 0.0241. (2) Strength 3: 1.292-1.302 vs eval-only 1.274, i.e. the NCA did not adapt; mug stays +15-19% (1.04 -> 1.19,
far outside noise) at every checkpoint, so training did not remove the mug cost. (3) Gains over v4_ptsG are almost all twoblobs
(4.2x -> 1.6-1.9x); other shapes are flat or slightly worse (ft15_s150 torus/trefoil/letterE +0.03-0.04 = 1-2 sigma, so
borderline). 8-seed: ft15_s150 1.317 vs eval-only s1.5 1.335 is within noise (twoblobs eval-only std 0.76). One training run
per config, no training-seed repeats, so small differences are not resolved. Best "hurts nothing beyond noise": ft15 step150 or
eval-only s1.5 (mug +4%); neither is a clear improvement over the other, and ft15 step150 is nearly the init (just 150 steps).
Render (docs/media/v5/c6_finetune_fill.png): the twoblobs gain is only ~4-5 stray cells reaching blob 2 (no real filling of it);
mug/letterE look the same except ft30 mug cavity a bit more ragged. Recommendation: keep fill_attract eval-only (s1.5, rho 1.5, K128)
if used at all; do not spend more compute on fine-tuning it. No control for this exact recipe without fill was run (v5_C1ctrl
is a different recipe: 800 steps, selected ckpt).

## W1. Browser port of fill_attract (web/), branch exp/v5-web-fill-attract

**What changed:** the C6(b) `fill_attract` term now runs in the browser sim; lr_chemo is not ported.
- scripts/export_web.py: flags --fill-attract/--fill-k/--fill-rho/--fill-sigma/--fill-gate override the checkpoint
  config; fill_* keys are written to weights.json only when fill_attract > 0 (absent = off, json/bin byte-identical
  to the shipped ones for v4_ptsG, checked with cmp/diff).
- web/src/lib/sim.ts: new compute pass `fillPointsFn` (one thread per probe point: PCG hash of step*K+k -> uniform
  point in [-1,1]^3, field occupancy via evalDnaProbe, density = sum of Gaussians (fill_sigma) over living cells,
  weight = relu(occ - min(1, dens/rho))), run before the cell pass only when fill_attract > 0. The cell pass adds
  fill_attract*(1 - fill_gate*own occupancy)/K * sum_k w_k*(pt-pos)/(|pt-pos|+1e-3) to the displacement, in the same
  sum as repulsion/chemotaxis/wall (python adds it to step_disp identically). Constants all from the manifest.
- web/src/lib/genome.ts exports pcg/u01 (existing RNG), dna.ts manifest type gets the optional fill_* keys.
- Probe points are stored in budOut after the N bud entries: the step pass already binds the WebGPU max of 8 storage
  buffers (a separate buffer failed validation in the headless run, which is how this was found).

**Verify (no training):** `cd web && bun run build` and `bun run check` pass. Exported
`export_web.py --ckpt runs/v4_ptsG/model.pt --fill-attract 1.5 --fill-k 128 --fill-rho 1.5 --out-dir <tmp>` (not web/public).
Headless Chrome (WebGPU via Metal works) on the built page served with those weights and with the unchanged export:
no WebGPU/WGSL warnings, both grow 1 -> 256 cells. Not checked: numerical equality with python (the PRNG differs by
design, and there is no readback harness), nor shape quality in the browser; python numbers are C6's.
**Verdict:** ported and loads/runs; behaviour with fill_attract absent is unchanged. Cost: one extra 128-thread pass
(each does a 256-cell density loop and one field MLP) plus a 128-iteration loop per cell.

## C7. Point-cloud field in the browser (eval-only on v4_ptsG), branch exp/v5-c7-pointcloud-field-in-browser

**What changed:** bench.py `--field-mode points|oracle|fit` + `--pc-radius/--pc-width`; PointCloudField built from the SAME
256 input points the browser gets, z from the encoder, NO genome fit (`points`). `oracle` = PointCloudField on the dense
8192-pt reference (upper bound, NOT shippable). scripts/render_field.py renders ref / fitted / pointcloud (docs/media/v5/c7_*.png).
Merged exp/v5-c6-long-range-chemotaxis first (fill flags). No training; model v4_ptsG; local MPS.
The rollout with no fit is deterministic at fire 1, so seed std is exactly 0 for pointcloud (8 seeds = 1 run); only the fitted
baseline has seed variance (per-shape std 0.0004-0.004 chamfer, mean-over-shapes norm chamfer 1.528 (3 seeds) vs 1.537 (8)).
The differences below are therefore deterministic, but they are per-SHAPE effects on 10 shapes (see per-shape swings), and this
bench is also the test set: the sweep was kept to 12 (radius, width) points and the choice below is by mean over all 10 shapes.

Commands: `.venv/bin/python scripts/bench.py --seeds 3 --field-mode points [--pc-radius R --pc-width W] [--seed-mode centroid]
[--fill-attract 1.5 --fill-k 128 --fill-rho 1.5] --out runs/bench/v5_C7_<name>.json`; baseline `--seeds 8 --out runs/bench/v5_C7_fit8.json`.

### Radius/width sweep (field = 256 input points; mean over 10 shapes; norm = chamfer/floor)
| radius \ width | 0.03 | 0.05 | 0.08 | 0.12 | 0.2 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| 0.07 | 1.580 | 1.306 | 1.249 | 1.308 | 1.482 |
| 0.095 (training value) | 1.505 | **1.466** | 1.249 | 1.318 | - |
| 0.12 | 1.491 | 1.482 | 1.247 | - | - |

Fitted field baseline: 1.537 (8 seeds), 1.528 (3). Training-default pointcloud (0.095/0.05): 1.466. Reference: v5_C1ctrl 1.543.
WARNING: the w 0.08 jump (1.47 -> 1.25) is almost entirely twoblobs (3.91 -> 1.40): a wider field lets a trickle (~14 cells) cross
the gap to blob 2. Excluding twoblobs, w 0.08 is 1.232, i.e. same as fitted (1.234) and worse than w 0.05 (1.195). Do not read it as a general gain.

### Headline (mean over 10 shapes, chamfer/floor; outside fraction; regrow chamfer)
| config | norm all | norm w/o twoblobs | outside | regrow chamfer | seeds |
| :--- | :---: | :---: | :---: | :---: | :---: |
| v4_ptsG fitted (browser today) | 1.537 | 1.234 | 0.275 | 0.0548 | 8 |
| v5_C1ctrl (other agent) | 1.543 | - | 0.284 | 0.0499 | 3 |
| pointcloud 256 pts, r.095 w.05 | 1.466 | 1.195 | 0.262 | 0.0538 | 8 (det.) |
| pointcloud 256 pts, r.095 w.08 | 1.249 | 1.232 | 0.303 | 0.0469 | 8 (det.) |
| ORACLE dense ref, r.095 w.05 | 1.397 | 1.117 | 0.254 | 0.0506 | 3 |
| ORACLE dense ref, r.095 w.08 | 1.186 | 1.165 | 0.291 | 0.0440 | 3 |
| fitted + fill (1.5/k128/rho1.5) | 1.309 | 1.237 | 0.293 | 0.0499 | 3 |
| pointcloud w.05 + fill | **1.227** | 1.192 | 0.266 | 0.0457 | 3 |
| pointcloud w.08 + fill | 1.282 | 1.281 | 0.317 | 0.0486 | 3 |
| pointcloud w.05 + centroid seed | 1.490 | 1.203 | 0.263 | 0.0539 | 3 |
| pointcloud w.08 + centroid seed | 1.240 | 1.225 | 0.291 | 0.0470 | 3 |
| pointcloud w.08 + fill + centroid | 1.283 | 1.278 | 0.311 | 0.0486 | 3 |
| fitted + centroid / fitted + fill + centroid | 1.524 / 1.300 | 1.253 / 1.242 | 0.292 / 0.286 | 0.0550 / 0.0494 | 3 |

### Per-shape chamfer/floor
| shape | fitted (8 seeds, ± std) | pc w.05 | pc w.08 | oracle w.08 | pc w.05 + fill |
| :--- | :---: | :---: | :---: | :---: | :---: |
| bunny | 1.65 ± 0.03 | 1.44 | 1.47 | 1.46 | 1.44 |
| teapot | 1.51 ± 0.04 | 1.39 | 1.42 | 1.41 | 1.39 |
| starfish3d | 1.02 ± 0.01 | 1.06 | 1.09 | 1.01 | 1.06 |
| torus | 1.17 ± 0.01 | 1.28 | 1.27 | 1.12 | 1.23 |
| helix | 1.08 ± 0.02 | 1.10 | 1.15 | 1.12 | 1.09 |
| trefoil | 1.15 ± 0.02 | 1.05 | 1.08 | 1.03 | 1.05 |
| mug | 1.04 ± 0.02 | 1.16 | 1.17 | 0.99 | 1.18 |
| letterE | 1.41 ± 0.03 | 1.24 | 1.32 | 1.33 | 1.23 |
| twoblobs | 4.26 ± 0.13 | 3.91 | 1.40 | 1.38 | 1.54 |
| plate_hole | 1.08 ± 0.02 | 1.04 | 1.11 | 1.01 | 1.05 |

### Renders (docs/media/v5/c7_{torus,helix,letterE,bunny,twoblobs}.png; fitted | pc w.05 | pc w.08)
Stranded clusters are NOT gone. Torus: both pointcloud columns still leave scattered cells inside the hole (2-3 stray cells at the
centre, many cells off the ring) and look more diffuse than fitted (norm 1.28 vs 1.17 = worse). Helix: similar, a bit looser, cells
spill off the tube. letterE: pointcloud fills the bars/gaps better (1.24 vs 1.41), visibly neater at w.05. bunny: still a blob (surface
reference vs volume filling; 1.44 vs 1.65). twoblobs: blob 2 empty at w.05; at w.08 a thin cluster of ~14 cells reaches it.
Cause: the field is now accurate, but the NCA (trained on this field at r.095/w.05) is limited by transport/stranding, not field quality;
the oracle (perfect dense field) only reaches 1.40 (w.05) / 1.19 (w.08), so the field accounts for at most ~0.14 of the 0.54 above floor.

### Verdict
- Pointcloud-from-256-points (default r.095 w.05) beats the fitted field modestly: 1.466 vs 1.537 (-0.07), mostly bunny/teapot/letterE/trefoil/twoblobs, hurting torus/mug/starfish by 0.06-0.12. Not a clear win per shape; shape-level swings exceed the mean gain.
- It removes the 600-step fit entirely (browser latency, determinism) at no loss on the headline, which is the main reason to ship it. Regrow is the same (0.0538 vs 0.0548).
- Best honest combo: pointcloud w.05 + fill_attract: 1.227 vs fitted + fill 1.309 (3 seeds each; fitted+fill is C6's recommendation). Regrow chamfer 0.0457 vs 0.0499.
- Width 0.08: only a twoblobs effect, do not tune width on this bench. Centroid seeding: no effect (+/-0.01).
- The oracle gap (1.40 vs 1.47 for w.05) shows the field is not the main bottleneck; remaining error is cell transport (stranding), which needs NCA dynamics/training changes.

## W2. Point-cloud field in the browser (web port of C7), branch exp/v5-web-pointcloud-field

**What changed:** the browser can run C7's `PointCloudField` instead of the per-mesh fitted DNAField, selected by weights.json.
- scripts/export_web.py: `--field-mode points|fit` (default fit), `--pc-radius 0.095 --pc-width 0.05`. Points mode adds
  `field_mode/pc_radius/pc_width` to the manifest; default export is byte-identical to the shipped web/public/weights.* (cmp).
- web/src/lib/sim.ts: `evalDnaProbe` branches on `fieldMode`: occupancy = sigmoid((r - min_j ||x - p_j||)/w) over the 256 input points
  (same as python: no length_scale exists on this branch, so no rescaling). It serves everything that probed the field: the 7-point
  cell stencil, chemotaxis gradient, fill_attract probe occupancy and fill gate. The 256 points are appended to the weights buffer
  after the weights (the step pass already binds the 8-storage-buffer max, so no new binding). In points mode no genome trainer or
  loss/DNA readbacks are created, no fit passes run, and loadShapeAndTune = encoder -> DNA, upload points, seed (growth starts at once).
  Dropped meshes and built-in shapes already go through the same 256-point sampler, so the encoder and the field get the same points.
  Amputation only edits cell slots, so the field is untouched. Added `getCells()/getTargetPoints()` and a `?debug` window hook for tests.
- web/src/App.svelte: readout shows "Field: Point cloud" and hides "+200 Fine-tune" in points mode.

**Verify (no training):** `bun run build` and `bun run check` pass. Exports (scratch dir, not web/public):
`export_web.py --ckpt runs/v4_ptsG/model.pt --field-mode points --fill-attract 1.5 --fill-k 128 --fill-rho 1.5` and the default export.
Headless Chrome (WebGPU/Metal, puppeteer-core): no WGSL/WebGPU errors (only a 404, favicon), both modes grow 1 -> 256 cells; points
mode reaches 256 by step ~48 for torus and bunny. Amputation (brush removes 250 of 256) then regrows to 256 in ~2 s in points mode.
Browser cells read back at step ~96 vs python (bench grow_loop, points field + same fill, 90 steps, 5 RNG seeds) on the SAME 256 points:

| shape | chamfer(cells, 256 input pts) web | same, python (mean +- std, 5 seeds) | chamfer(web, python) | python vs python (seed noise) |
|---|---|---|---|---|
| torus | 0.0733 | 0.0726 +- 0.0007 | 0.0429 +- 0.0008 | 0.0436 +- 0.0014 |
| bunny | 0.0526 | 0.0523 +- 0.0008 | 0.0373 +- 0.0014 | 0.0371 +- 0.0008 |

**Verdict:** the browser rollout is statistically indistinguishable from python: web-vs-python distance equals python seed-to-seed
distance, and the score against the input points is within 0.001 (one browser run each; step 96 vs 90 steps, an unmatched RNG).
Quality claims are C7's (points w.05 + fill 1.227 vs fitted + fill 1.309, chamfer/floor), not re-measured here. Not done: fit-mode
numeric check against python (only that it still grows to 256).

## C8. Combos, eval-only (branch exp/v5-c8-combos-eval-only): C2 death + C5 1024 + C6 fill + C7 points field

**What changed.** Merged exp/v5-c2-cell-death and exp/v5-c5-more-cells into the C6+C7 branch (conflicts in model.py, bench.py,
train_3d.py, log resolved by keeping every opt-in). One real interaction: with length_scale s != 1 the C6 terms now scale too
(fill_sigma and lr_chemo probe radii x s, long-range displacement x s), so s = 1 is bit-identical. bench.py: `--death-p/--death-k`
overrides. New scripts/render_c8.py. No training.
Verified after the merge: plain bench on v4_ptsG reproduces the A1 table exactly (mean norm 1.53, same per-shape numbers);
C7 best (`--field-mode points --pc-radius 0.095 --pc-width 0.05 --fill-attract 1.5 --fill-k 128 --fill-rho 1.5`) = 1.227; a 3-step
train_3d.py (with --death-p/--fill-attract/--lr-chemo) runs. Seeds = 3 (the points-field rollout has no fit; fill's random
probe points are seeded per bench seed, so std is small but non-zero).

### a) Death rule on v4_ptsG + points field + fill (cmd: C7 best + `--death-p P --death-k K`; 3 seeds)
| death | norm all | norm w/o twoblobs | twoblobs norm | outside | regrow chamfer |
| :--- | :---: | :---: | :---: | :---: | :---: |
| no death (C7 best) | 1.227 | 1.192 | 1.54 | 0.266 | 0.0457 |
| p 0.1 / k 3 | 1.240 | 1.189 | 1.70 | 0.265 | 0.0461 |
| p 0.1 / k 6 | 1.226 | 1.190 | 1.55 | 0.266 | 0.0457 |
| p 0.2 / k 3 | 1.456 | 1.188 | 3.86 | 0.271 | 0.0511 |
| p 0.2 / k 6 | 1.234 | 1.188 | 1.65 | 0.267 | 0.0461 |
| p 0.3 / k 3 | 1.475 | 1.192 | 4.03 | 0.273 | 0.0536 |
| p 0.3 / k 6 | 1.254 | 1.190 | 1.83 | 0.264 | 0.0472 |

**Verdict a): no win.** Without twoblobs every setting is 1.188-1.192 vs 1.192 (no death): identical to noise. Cells stay at 256
(slots are refilled). Aggressive settings (k 3 with p 0.2/0.3) kill the trickle of cells crossing to the second blob and
wreck twoblobs (1.54 -> 3.9-4.0); p 0.1/k 6 is a no-op (1.226). Even with the sharp point field, off-shape cells do not sit below
occupancy 0.1-0.3 long enough to matter. Not shipped.

### b) 1024-cell seed-inside checkpoint (runs/v5_C5_1024seed2; `--max-cells 1024 --seed-mode centroid`; 3 seeds; absolute chamfer)
fit = browser genome fit (as in C5b); ptsU = points field r0.095/w0.05; ptsS = scaled by length_scale 0.63 (r0.06/w0.0315); fill = C7 fill flags.
| config | mean abs chamfer | w/o twoblobs | outside | bunny / teapot | torus / helix / mug / letterE | twoblobs |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| s2_400_fit | 0.0462 | 0.0464 | 0.430 | 0.042 / 0.0431 | 0.0685 / 0.0522 / 0.0498 / 0.0444 | 0.0435 |
| s2_400_fitfill | 0.0485 | 0.0491 | 0.441 | 0.0421 / 0.0433 | 0.0748 / 0.0586 / 0.0612 / 0.0436 | 0.043 |
| s2_400_ptsU | 0.0501 | 0.0499 | 0.488 | 0.0362 / 0.0382 | 0.0759 / 0.0664 / 0.0656 / 0.0449 | 0.0515 |
| s2_400_ptsUfill | 0.0502 | 0.0502 | 0.489 | 0.0357 / 0.0386 | 0.0788 / 0.0663 / 0.0694 / 0.0431 | 0.05 |
| s2_400_ptsS | 0.0543 | 0.0538 | 0.420 | 0.0325 / 0.0349 | 0.0871 / 0.0722 / 0.0731 / 0.0543 | 0.0587 |
| s2_400_ptsSfill | 0.0545 | 0.0539 | 0.417 | 0.0318 / 0.038 | 0.0874 / 0.0726 / 0.0737 / 0.0537 | 0.059 |
| s2_F_fit | 0.0497 | 0.0493 | 0.417 | 0.0439 / 0.0444 | 0.0738 / 0.0562 / 0.0509 / 0.0475 | 0.0525 |
| s2_F_fitfill | 0.0535 | 0.0540 | 0.431 | 0.044 / 0.0448 | 0.0938 / 0.0604 / 0.0645 / 0.0469 | 0.0493 |
| s2_F_ptsU | 0.0515 | 0.0514 | 0.477 | 0.0359 / 0.039 | 0.0815 / 0.0639 / 0.0696 / 0.0468 | 0.0532 |
| s2_F_ptsUfill | 0.0547 | 0.0551 | 0.491 | 0.0369 / 0.0408 | 0.0924 / 0.0699 / 0.0821 / 0.0453 | 0.0514 |
| s2_F_ptsS | 0.0546 | 0.0547 | 0.403 | 0.0326 / 0.0362 | 0.0931 / 0.0691 / 0.0782 / 0.0516 | 0.0535 |
| s2_F_ptsSfill | 0.0548 | 0.0549 | 0.401 | 0.0326 / 0.038 | 0.0939 / 0.0691 / 0.0803 / 0.0504 | 0.0538 |
(s2_400 = step 400, best-of-8 on this bench so optimistic; s2_F = final; refs: ptsG@256 0.0544 / 0.0456 w/o twoblobs.)

**Verdict b): no win.** At 1024 the fitted field is the best of the six for both checkpoints (0.0462 / 0.0497). The points field
helps only bunny/teapot (reference is a surface, fewer cells inside = lower chamfer) and hurts torus, helix, mug, twoblobs
(+0.005-0.025). The length-scaled radius is worse than the unscaled one: a 256-point input cannot support a thinner field. Fill
hurts at 1024 (mug 0.050 -> 0.061-0.082, torus 0.0685 -> 0.075-0.094). Death not run at 1024 since a) showed no gain.

### Best 256 config vs v4_ptsG vs v5_C1ctrl (chamfer mean +- std over 3 seeds; (chamfer/floor))
Best = v4_ptsG + `--field-mode points --pc-radius 0.095 --pc-width 0.05 --fill-attract 1.5 --fill-k 128 --fill-rho 1.5`.
| shape | v4_ptsG (fit) | v5_C1ctrl | best 256 | outside best / ptsG |
| :--- | :---: | :---: | :---: | :---: |
| bunny | 0.0464±0.0007 (1.63) | 0.0469±0.0007 (1.65) | 0.0409±0.0004 (1.44) | 0.775 / 0.798 |
| teapot | 0.0435±0.0003 (1.50) | 0.0437±0.0012 (1.51) | 0.0403±0.0006 (1.39) | 0.780 / 0.820 |
| starfish3d | 0.0438±0.0004 (1.01) | 0.0449±0.0002 (1.04) | 0.0461±0.0005 (1.06) | 0.055 / 0.042 |
| torus | 0.0612±0.0004 (1.16) | 0.0611±0.0009 (1.16) | 0.0650±0.0005 (1.23) | 0.083 / 0.018 |
| helix | 0.0455±0.0003 (1.09) | 0.0476±0.0011 (1.14) | 0.0454±0.0001 (1.09) | 0.132 / 0.115 |
| trefoil | 0.0422±0.0004 (1.14) | 0.0442±0.0010 (1.20) | 0.0389±0.0002 (1.05) | 0.078 / 0.167 |
| mug | 0.0547±0.0008 (1.04) | 0.0547±0.0002 (1.04) | 0.0618±0.0001 (1.18) | 0.143 / 0.039 |
| letterE | 0.0374±0.0005 (1.39) | 0.0367±0.0012 (1.37) | 0.0329±0.0002 (1.23) | 0.266 / 0.414 |
| twoblobs | 0.1327±0.0040 (4.20) | 0.1336±0.0013 (4.23) | 0.0487±0.0008 (1.54) | 0.254 / 0.216 |
| plate_hole | 0.0362±0.0006 (1.10) | 0.0363±0.0006 (1.10) | 0.0347±0.0000 (1.05) | 0.098 / 0.129 |
| **mean** (norm / outside / regrow / abs / norm w/o twoblobs) | 1.528 / 0.276 / 0.0546 / 0.0544 / 1.230 | 1.543 / 0.284 / 0.0499 / 0.0550 / 1.245 | **1.227 / 0.266 / 0.0457 / 0.0455 / 1.192** | |

Beyond noise (fit std <= 0.0012 abs): better on bunny (-0.0055), teapot (-0.0032), trefoil (-0.0033), letterE (-0.0045), twoblobs
(-0.084), plate_hole (-0.0015); WORSE on starfish3d (+0.0023), torus (+0.0038, outside 0.018 -> 0.083), mug (+0.0071, outside
0.039 -> 0.143); helix equal. Excluding twoblobs the gain is only 1.230 -> 1.192 (3%); about 90% of the headline gain is twoblobs.

### Renders (docs/media/v5/c8_{torus,helix,letterE,bunny,twoblobs,mug}.png: reference | v4_ptsG | best 256 | best 1024 (s2@400 fit, centroid seed); torus/helix/letterE/mug LOOKED AT)
Stranded clusters are NOT gone. 256 best: torus ring is more ragged and the hole has stray cells (outside 0.03 -> 0.07); mug wall is
more diffuse with scattered interior cells (outside 0.04 -> 0.15); helix about unchanged; letterE fills stem and bars better (the one
clear visual gain). 1024: a spiral clump in the torus hole, a cluster on the helix axis, a detached strip in the E gap (outside
0.23 / 0.36 / 0.61); twoblobs clearly better; mug denser and good.

**Recommendation.** Ship runs/v4_ptsG/model.pt at 256 cells with the point-cloud field (r 0.095, w 0.05, no genome fit) plus
fill_attract 1.5 / fill_k 128 / fill_rho 1.5 only if the twoblobs/letterE/bunny/teapot/trefoil gain is worth the torus/mug/starfish
regression; otherwise keep v4_ptsG fitted. No 1024 cells (no gain except twoblobs, ragged elsewhere), no death rule (no-op or harmful).
vs v5_C1ctrl (1.543) the best 256 config is 1.227 (twoblobs-driven; 1.192 vs 1.245 without it). The bench is the test set and this was
a ~25-config sweep over it, so the 3% non-twoblobs gain is optimistic.

## C9a. Adaptive spacing, eval-only (branch exp/v5-c9-adaptive-spacing-and-offshape-loss)

**What changed (no training).** `model.adaptive_repel_r(points, c, lo, hi)`; bench.py `--adapt-c C --adapt-lo --adapt-hi [--adapt-fill]`:
per shape, repel_r = clamp(C * mean nearest-neighbour distance of the 256 INPUT points, lo, hi) (before the length_scale
multiplier; sigma_near/sigma_far are perception kernels the NCA was trained with, so left alone; `--adapt-fill` also scales
fill_sigma by repel_r/0.11). Calibration (scripts/calib_spacing.py): 200 procedural training-family shapes (seed 31337, not the
bench). Training inputs are relaxed to min-dist 0.16 (median d_nn 0.0929 -> c 1.18) but the bench/browser inputs are iid volume
points, so I calibrated on iid samples of the same families (relaxation switched off): median d_nn 0.0680 (5/95 pct
0.056/0.084) -> **c = 1.618** gives 0.11 at the median training shape. Resulting radii on the bench inputs: bunny/teapot 0.144-0.146
(surfaces, FPS points), starfish 0.112, torus 0.127, mug 0.133, helix 0.107, trefoil 0.091, plate_hole 0.084, twoblobs 0.081,
letterE 0.067. Two clamps tried: "shrink" [0.06, 0.11] (only smaller than ptsG's 0.11), "two" [0.06, 0.14].
Commands: `scripts/c9a_sweep.sh` (v4_ptsG, 3 seeds, MPS); P = `--field-mode points --pc-radius 0.095 --pc-width 0.05 --fill-attract 1.5 --fill-k 128 --fill-rho 1.5`.
10 configs total (6 new, 4 refs from earlier entries).

| config | norm all-10 | norm excl twoblobs | outside | regrow | bunny | teapot | starf | torus | helix | trefoil | mug | letterE | twoblobs | plate |
| :-- | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: |
| v4_ptsG fitted (ref) | 1.528 | 1.230 | 0.276 | 0.0546 | 1.63 | 1.50 | 1.01 | 1.16 | 1.09 | 1.14 | 1.04 | 1.39 | 4.20 | 1.10 |
| v5_C1ctrl (ref) | 1.543 | 1.245 | 0.284 | 0.0499 | 1.65 | 1.51 | 1.04 | 1.16 | 1.14 | 1.20 | 1.04 | 1.37 | 4.23 | 1.10 |
| points+fill, fixed 0.11 (C8 best) | 1.227 | 1.192 | 0.266 | 0.0457 | 1.44 | 1.39 | 1.06 | 1.23 | 1.09 | 1.05 | 1.18 | 1.23 | 1.54 | 1.05 |
| fitted + adapt shrink | 1.539 | 1.220 | 0.233 | 0.0543 | 1.63 | 1.50 | 1.01 | 1.16 | 1.09 | 1.16 | 1.04 | 1.33 | 4.41 | 1.06 |
| fitted + adapt two-sided | 1.557 | 1.239 | 0.247 | 0.0547 | 1.71 | 1.62 | 1.01 | 1.14 | 1.09 | 1.16 | 1.03 | 1.33 | 4.41 | 1.06 |
| points+fill + adapt shrink | 1.270 | 1.189 | 0.237 | 0.0471 | 1.44 | 1.39 | 1.06 | 1.23 | 1.08 | 1.08 | 1.18 | 1.18 | 2.00 | 1.06 |
| points+fill + adapt two-sided | 1.278 | 1.198 | 0.248 | 0.0472 | 1.51 | 1.47 | 1.06 | 1.20 | 1.08 | 1.08 | 1.14 | 1.18 | 2.00 | 1.06 |
| points+fill + adapt shrink + fill_sigma | 1.275 | 1.205 | 0.236 | 0.0498 | 1.44 | 1.39 | 1.06 | 1.23 | 1.09 | 1.08 | 1.18 | 1.29 | 1.91 | 1.08 |
| points+fill + adapt two-sided + fill_sigma | 1.282 | 1.212 | 0.245 | 0.0498 | 1.51 | 1.47 | 1.06 | 1.20 | 1.09 | 1.08 | 1.14 | 1.29 | 1.91 | 1.08 |

**Verdict C9a: hypothesis 1 not supported; nothing to ship.** The only consistent effect is that outside-fraction drops
(0.266 -> 0.237 points+fill, 0.276 -> 0.233 fitted), but chamfer/floor does not follow: excl-twoblobs 1.192 -> 1.189 (points+fill) and
1.230 -> 1.220 (fitted) are within noise of the fixed radius (fit-seed std ~0.01-0.03 on the per-shape ratios), twoblobs gets WORSE
(1.54 -> 2.0; its smaller radius 0.081 stops the trickle into the second blob), trefoil worse (1.05 -> 1.08), torus/mug/bunny identical or
slightly different, only letterE improves (1.23 -> 1.18, -4%; the one shape the hypothesis predicted). The two-sided clamp
(bigger radius on bunny/teapot/mug/torus) is worse everywhere. Scaling fill_sigma with it is worse on letterE. So repel radius is not what strands cells.
The rest of the sweep: the adaptive radius is cheap and harmless but pointless; not carried into the C9b training (kept fixed 0.11).

## C9b. Fine-tune with an off-shape hinge loss (v4_ptsG init; Colab L4 x2 + local MPS control)

**What changed.** train_3d.py: `--offshape-weight W` and `--offshape-tau` (default 0.08, about the 256-point spacing): extra loss
W * mean over living cells of relu(distance to nearest target point - tau), on both the grow and regrow states (uses `alive`, like the
stray term, so no division-killing gradient). The existing Chamfer already has c2t (1.35 x [0.7 mean + 0.3 worst-24], squared distances),
so this adds a linear hinge on every cell. Training field = PointCloudField(target points, r 0.095, w 0.05) = bench points mode (that is
what --point-field does; v4_ptsG was trained that way). Fixed repel_r 0.11 (C9a showed no gain from adaptive). Fill on (1.5 / 128 / 1.5).
Same init, seed, data and schedule for all three runs (loss weights are the only difference):
`python scripts/train_3d.py --init-from runs/v4_ptsG/model.pt --batch-size 12 --lr 1e-4 --t-grow 45 --t-regrow 24 --fire-rate 1.0 --max-births-train 12 --dna-noise 0.08 --enc-lr-factor 0.0 --deep-supervision --saturation-weight 0.05 --rotate-augment --surface-frac 0.25 --val-every 100 --repel-r 0.11 --chemotaxis 0.15 --point-field --ot-weight 1.0 --val-steps 90 --bench-seeds 0 --fill-k 128 --fill-rho 1.5 --fill-attract 1.5 --no-select-best --save-every 150 --steps 600 [--offshape-weight W] --run-name <run>`
(the v5_C6ft recipe: bs 12, lr 1e-4 cosine, t_grow 45, fire 1.0, deep-sup, rotate, surface .25, OT 1.0, noise .08, --no-select-best, --save-every 150).
- v5_C9b_lo: W = 3 (Colab L4, 1071 s). v5_C9b_hi: W = 15 (Colab L4, stopped at step ~450 by the kill rule). v5_C9b_ctrl: W = 0 (local MPS, 1055 s).
Bench every checkpoint: `bench.py --ckpt runs/<run>/ckpt_step<N>/model.pt --seeds 3 --field-mode points --pc-radius 0.095 --pc-width 0.05`
(fill read from the checkpoint). Kill rule (step 300 excl-twoblobs worse than the eval-only start, 1.192): hi 1.227 -> stopped; lo 1.187 -> kept;
ctrl 1.201 would also trip it, but it is the control and was almost done, so it ran to the end. 12 checkpoint benches, 3 training runs, single seed each.

### chamfer/floor, 3 fit seeds (fit std ~0.001-0.04 per shape; training-run variance is NOT in this and is ~0.01-0.02 on the means)
| ckpt | all-10 | excl twoblobs | outside | regrow | bunny | teapot | starf | torus | helix | trefoil | mug | letterE | twoblobs | plate |
| :-- | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: |
| v4_ptsG fitted (ref) | 1.528 | 1.230 | 0.276 | 0.0546 | 1.63 | 1.50 | 1.01 | 1.16 | 1.09 | 1.14 | 1.04 | 1.39 | 4.20 | 1.10 |
| v4_ptsG points+fill eval-only (start) | 1.227 | 1.192 | 0.266 | 0.0457 | 1.44 | 1.39 | 1.06 | 1.23 | 1.09 | 1.05 | 1.18 | 1.23 | 1.54 | 1.05 |
| v5_C9b_ctrl_s150 | 1.240 | 1.208 | 0.261 | 0.0460 | 1.44 | 1.41 | 1.09 | 1.25 | 1.09 | 1.09 | 1.20 | 1.25 | 1.53 | 1.06 |
| v5_C9b_ctrl_s300 | 1.231 | 1.201 | 0.261 | 0.0455 | 1.46 | 1.40 | 1.10 | 1.25 | 1.09 | 1.06 | 1.18 | 1.23 | 1.50 | 1.03 |
| v5_C9b_ctrl_s450 | 1.214 | 1.190 | 0.263 | 0.0452 | 1.43 | 1.39 | 1.09 | 1.23 | 1.11 | 1.05 | 1.18 | 1.22 | 1.42 | 1.02 |
| v5_C9b_ctrl_s600 | 1.228 | 1.214 | 0.272 | 0.0457 | 1.45 | 1.38 | 1.11 | 1.25 | 1.12 | 1.08 | 1.15 | 1.30 | 1.36 | 1.07 |
| v5_C9b_lo_s150 | 1.226 | 1.185 | 0.260 | 0.0458 | 1.43 | 1.37 | 1.04 | 1.25 | 1.09 | 1.04 | 1.16 | 1.23 | 1.59 | 1.05 |
| v5_C9b_lo_s300 | 1.233 | 1.187 | 0.263 | 0.0463 | 1.44 | 1.40 | 1.07 | 1.24 | 1.09 | 1.03 | 1.16 | 1.22 | 1.65 | 1.04 |
| v5_C9b_lo_s450 | 1.297 | 1.252 | 0.277 | 0.0488 | 1.52 | 1.50 | 1.12 | 1.30 | 1.18 | 1.10 | 1.24 | 1.25 | 1.70 | 1.08 |
| v5_C9b_lo_s600 | 1.373 | 1.322 | 0.285 | 0.0511 | 1.67 | 1.62 | 1.19 | 1.35 | 1.25 | 1.12 | 1.30 | 1.29 | 1.84 | 1.11 |
| v5_C9b_hi_s150 | 1.233 | 1.196 | 0.271 | 0.0461 | 1.41 | 1.39 | 1.07 | 1.24 | 1.09 | 1.07 | 1.16 | 1.24 | 1.57 | 1.07 |
| v5_C9b_hi_s300 | 1.263 | 1.227 | 0.265 | 0.0469 | 1.51 | 1.49 | 1.07 | 1.26 | 1.11 | 1.07 | 1.20 | 1.27 | 1.59 | 1.06 |
| v5_C9b_hi_s450 | 1.267 | 1.225 | 0.265 | 0.0473 | 1.50 | 1.51 | 1.10 | 1.26 | 1.10 | 1.05 | 1.19 | 1.27 | 1.65 | 1.05 |

### Verdict C9b: no win; hypothesis 2 not supported.
- Outside-fraction is NOT reduced by the extra loss (0.260-0.263 at steps 150-300, same as control 0.261-0.263 and eval-only 0.266; hi 0.265-0.271).
  This is the headline for the hypothesis: even penalising every cell beyond 0.08 of the target directly, the off-shape fraction at 2x spacing does not move.
- Low weight (3) at steps 150/300: excl-twoblobs 1.185 / 1.187 vs control 1.208 / 1.201 vs eval-only 1.192: a 0.015-0.02 edge over the control at those two steps,
  which is the size of the checkpoint-to-checkpoint jitter (control alone moves 1.190-1.214 across steps), and twoblobs is worse (1.59-1.65 vs 1.50-1.53). By step 450/600 lo degrades badly
  (1.252 / 1.322; teapot, torus, helix, bunny all +0.1 or more) while the control stays 1.19-1.21. So the loss makes late training unstable rather than better.
- High weight (15): worse than control at every step (1.196 / 1.227 / 1.225); stopped.
- The control itself does not improve on the eval-only start (1.192) at any step except noise-level 1.190 at step 450; so the whole fine-tune recipe is a no-op for this target, as in C6b.
- Renders (docs/media/v5/c9_{torus,helix,letterE,mug,bunny,twoblobs}.png: reference | ptsG fitted | ptsG points+fill | C9b control step300 | C9b lo step300; torus/helix/letterE/mug LOOKED AT):
  indistinguishable by eye among the three points+fill columns. Torus ring ragged with a hole that has no big stranded cluster in any column (outside 0.07-0.09), helix coils broken
  into sparse patches (spills at the end of the strands, outside 0.11-0.15, lo slightly worse), letterE well formed (stem + bars; lo marginally cleaner, 0.0327 vs 0.0333 control: noise),
  mug wall diffuse with scattered interior cells in all points+fill columns versus the cleaner fitted ptsG column (0.0548). The visual impression is spread-out sparse scatter at 256 cells,
  not clumps: most "outside" cells are the ragged boundary within a few spacings, not detached clusters.

### C9 recommendation
Ship nothing from C9. Best single config remains the C8 one: v4_ptsG weights unchanged, points field (r 0.095, w 0.05) + fill 1.5/128/1.5, fixed repel_r 0.11
(excl-twoblobs 1.192, all-10 1.227) or, if the torus/mug/starfish regression matters, keep v4_ptsG fitted (1.230 / 1.528). Adaptive spacing (C9a) and the off-shape loss (C9b)
are both within noise of those and are left opt-in (default off). Total configs touched on the bench in C9: 6 adaptive-eval + 12 checkpoints. Colab sessions stopped.

## S. Integration and ship (branch exp/v5-honest-eval-and-model-improvements)

**What changed:** merged C3, then C9 (carries C2, C5, C6, C7, C8, C9), then the web point-cloud branch (W1, W2); conflicts only in
train_3d.py (config fields kept from both sides, one `select_best`; online-data batches are cut to `batch_size - n_fit` so
`--online-data` composes with `--fit-frac`) and this log (all entries kept, ordered A, B, colab, C1, C2, C3, C5, C5b, C6, C6b, W1, C7, W2, C8, C9).
Shipped: `export_web.py --ckpt runs/v4_ptsG/model.pt --field-mode points --fill-attract 1.5 --fill-k 128 --fill-rho 1.5` ->
web/public/weights.bin (unchanged bytes: same weights) + weights.json (adds field_mode/pc_*/fill_*). Browser default is now: no genome fit,
growth starts at once; fit mode stays available via `export_web.py --field-mode fit`. UI copy no longer says the genome is fine-tuned.

**Checks after merge (defaults must stay bit-identical to v4):**

| check | result |
|---|---|
| (a) `bench.py --ckpt runs/v4_ptsG/model.pt --seeds 3` vs runs/bench/v4_ptsG.json | summary identical (norm chamfer 1.5276) |
| (b) same + `--field-mode points --fill-attract 1.5 --fill-k 128 --fill-rho 1.5` vs runs/bench/c8_best256.json | summary identical, 1.2272 mean chamfer/floor (C8: 1.227) |
| (c) `train_3d.py --init-from runs/v4_ptsG/model.pt --steps 3`; plus `--online-data --broad-frac 0.5 --fit-frac 0.5 --fit-pool 8 --fit-steps 5 --offshape-weight 0.1 --steps 2` | both run |
| (d) `cd web && bun install && bun run build && bun run check` | build ok, 0 errors 0 warnings |
| (e) default `export_web.py` (pre-ship) vs committed web/public/weights.* | byte-identical (cmp) |

**Headless Chrome WebGPU (W2 recipe, puppeteer-core, `vite preview` of the built app with the shipped weights):** no WGSL/WebGPU errors
(only the favicon 404); starfish and torus reach 256 cells in ~1.5 s wall (point-cloud field, no fit); amputation (brush kills 250, 6 survive,
read-back shows ~50) regrows to 256 in ~1.5 s. Readout shows "Field: Point cloud".

**Verdict:** shipped v5 = v4_ptsG weights + point-cloud field + fill_attract. Honest bench (3 seeds, bench shapes also used to choose settings):
1.23x the noise floor vs v4's 1.53x and v3's 1.90x; excluding the disconnected two-blobs shape 1.19x vs 1.23x (small gain). Torus (0.061 -> 0.065),
mug (0.055 -> 0.062) and starfish (0.044 -> 0.046) are slightly worse than v4 fitted. No training change beat v4_ptsG.
Not removed: scripts/c9a_sweep.sh (referenced by the C9a entry for reproducibility).
