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
