# Experiment v4 — diagnosis and fine-tune session (worktree: exp/mitosis-v4-finetune)

## Results (2026-12-09 overnight) — shipped: runs/v4_ptsG -> web/public/weights.bin

Mean weighted Chamfer, 8 shapes (4 held-out + 4 unseen procedural), step 90:

| pipeline | v3 | v4_chemoB | v4_ptsG (shipped) |
|---|---|---|---|
| encoder DNA + 60-gen ES (old browser) | 0.047 | 0.037 | 0.037 |
| per-mesh genome fit, 600 Adam steps (new browser) | — | 0.0265 | **0.0256** |
| point-field oracle | — | 0.025 | 0.022 |

What was wrong: every shape grew the same ellipsoid blob. The DNAField decodes to a fat field (IoU ~0.5,
bigger/Fourier fields don't help) and the NCA mostly ignored it. Fixes: (1) fixed chemotaxis prior — cells
drift up the field gradient; (2) browser fine-tunes the DNAField *weights* + DNA per mesh on the GPU
(web/src/lib/genome.ts) instead of ES on DNA only; (3) repel_r 0.14 -> 0.11; (4) light fine-tune with the
point-field oracle + OT. 1500 genome steps is worse than 600 (0.028). Visuals: docs/media/v4/.


Status: PROPOSAL, not yet run. Base checkpoint: `runs/mitosis_3d_v3/model.pt` (75,288 params,
the weights currently exported to `web/public/weights.bin`).

## What the existing results actually say

Composite (weighted) Chamfer means over the 4 held-out 3D shapes, from `runs/*/summary.json`:

| run | zero-shot | after ES | regrown | notes |
|---|---|---|---|---|
| 2d_v1 | 2.87 | 1.82 | 2.97 | broken (pre-fix) |
| 2d_v2 | 0.034 | 0.015 | 0.015 | **best 2D**; ES halves error |
| 2d_v3 | 0.019 | 0.017 | 0.022 | best zero-shot, ES barely helps |
| 2d_v4_hox | 0.039 | 0.034 | 0.069 | regrowth regresses |
| 2d_v5_dna_sdf | 0.024 | 0.020 | 0.025 | |
| 3d_v1 (1200 st, bs16) | 0.036 | 0.034 | 0.028 | best 3D zeroshot/regrown; only 181–204 cells grown |
| 3d_v2 (800 st, bs12) | 0.112 | 0.122 | 0.193 | bad |
| 3d_v3 (900 st, bs12) | 0.053 | 0.048 | 0.051 | shipped; ES *hurts* starfish/torus |

Caveats: single seed, n=4 shapes, and `best_state` checkpoint selection in `train_3d.py`
picks the checkpoint from the single luckiest *training batch* (`cur_ch` per step), not a
validation set. Cross-version comparisons are also shaky because sigma/repel constants are
hardcoded in `export_web.py` rather than stored in the checkpoint.

## Oracle diagnostics run on v3 (and v1), 2026-12-09 — the key finding

Held-out + fresh procedural shapes, rollout exactly as eval (45 steps, fire=1.0):

1. **Conditioning is used.** Zero / random / negated DNA give 2–4× worse Chamfer than
   encoder DNA. The NCA is not ignoring DNA.
2. **Optimizing DNA itself does not fix it.** Gradient-oracle DNA (backprop through the
   rollout Chamfer, 60 Adam steps) barely improves or worsens final Chamfer
   (v3: starfish 0.039→0.042, torus 0.078→0.081, bunny 0.059→0.048, teapot 0.050→0.048).
   Gradient-oracle on DNAField BCE lowers BCE a lot (e.g. bunny 0.61→0.38) while rollout
   Chamfer often gets *worse*. ⇒ The browser ES (which optimizes exactly that BCE through
   DNAField only) is optimizing a proxy the grown shape doesn't follow. This is why ES
   hurts starfish/torus in v3.
3. **Not mainly a generalisation gap.** Fresh *procedural* (in-distribution) shapes score
   0.039–0.047 zero-shot vs 0.039–0.078 held-out. Even in-distribution it grows blobs ⇒
   underfitting / dynamics, not encoder memorisation.
4. **DNA saturates.** For torus, 54% of encoder DNA dims have |dna|>0.9 (tanh saturation);
   ES perturbations there are clamped away, wasting half the search.
5. **Timing mismatch.** Training: `t_grow=28`, fire_rate 0.85, max_births 16, loss only at
   steps 28 and after regrowth. Eval/browser: fire 1.0, max_births 12, 45+ steps, run
   indefinitely. Cells saturate (~step 25) and most shape refinement happens steps 25–35,
   which training never supervises at the right horizon. Hox coords track positions
   exactly (RMSE 0.000), so `local_coord` ≈ world pos — the DNA stencil is effectively a
   world-space occupancy readout, and cells sitting in the torus hole still get pushed
   there by division/count pressure.
6. **Data mismatch for the browser use-case.** Training targets are *volume-filled* solids
   (rejection-sampled inside SDFs, 5 procedural families, pool of 512 refreshed slowly).
   Browser inputs are *surface* meshes (FPS of vertices, 256 pts). A volume blob covering a
   surface-sampled bunny/teapot is partly unavoidable under current training.

Conclusion: **more encoder/DNAField pre-training alone will not fix shape fidelity.**
The bottleneck is the joint NCA dynamics: it can only grow a generic blob family weakly
steered by DNA. Fine-tuning (post-training) the whole stack for DNA-steerability and
browser-matched rollouts is the cheaper, higher-value first move. A bigger scratch
pre-train is phase 2 only if fine-tuning plateaus.

## Proposed session

### Phase 0 (30 min, no training) — freeze the ruler
- Add `scripts/diag_oracle.py`: the oracle tests above + per-step Chamfer curve,
  DNA saturation, occupancy@cells. Re-runnable for every future checkpoint.
- Add a fixed validation set (8 procedural seeds never trained on + the 4 held-out) and
  replace lucky-batch `best_state` with best-on-validation evaluated every 250 steps.
- Store `sigma_near/sigma_far/repel_r/hidden/...` in the checkpoint; `export_web.py`
  reads them instead of hardcoding.

### Phase 1 (main event, ~1–2 h on T4 / check MPS speed) — fine-tune v3, don't retrain scratch
Load v3, unfreeze all, changes vs `train_3d.py` defaults:
- **Rollout matched to browser/eval:** `t_grow=45`, `fire_rate=1.0`, `max_births=12`.
- **Deep supervision:** Chamfer+count loss at steps 15/28/45 (weights 0.3/0.3/1.0), not
  endpoint-only through 45 chaotic steps.
- **DNA-steerability augmentation (the post-training lever):** DNA noise σ 0.02 → 0.20
  around encoder DNA, plus 20% of batch items get a *swapped* DNA paired with that DNA's
  own shape as target. The NCA cannot satisfy these by growing its favourite blob.
- **Anti-saturation:** small penalty on mean(|dna|) or scale encoder head output ×0.7
  during fine-tune; keep DNA in the responsive range for browser ES.
- **LR:** NCA 5e-4, encoder+DNAField 5e-4 (not ×0.12 — the field must move with the NCA),
  cosine → 1e-4, ~1500 steps, batch 12–16. Keep regrowth phase (t_regrow 24) but also
  supervise its endpoint only.
- **Data:** add surface-shell sampling for half the targets (points pushed to the SDF
  boundary / FPS of a dense surface-ish sample) so bunny/teapot/browser meshes match
  training; add random SO(3) rotation augmentation of target (+encoder input is the
  rotated cloud, DNAField queried in rotated frame consistently via Hox=pos).

### Phase 2 (only if Phase 1 plateaus) — scratch pre-train v4
Bigger: hidden 256, channels 24, dna_dim 64, dna_hidden 128 (~250k params; WGSL step cost
grows but 256 cells is tiny), on-the-fly shape generation (no 512 pool), 3000–5000 steps
on T4/A100, curriculum t_grow 28→45. Browser changes needed: `DNA_DIM/DNA_H/HIDDEN/
CHANNELS` are hardcoded in `sim.ts`/`dna.ts` — read from `weights.json` manifest instead.

### Browser post-training change (separate, cheap, do after Phase 1 measurement)
Current ES optimizes DNAField BCE only. Options, in order:
1. Keep ES but fix saturation + start from fine-tuned encoder (Phase 1 makes this work).
2. Hybrid objective: BCE + a term scoring DNAField occupancy *at grown cell positions*
   (needs a readback loop — moderate WGSL work).
3. Full rollout-Chamfer ES in WGSL (64 candidates × 45 steps × pairwise) — likely
   feasible but a big refactor; only worth it if (1) still leaves ES≠Chamfer gap.
   The oracle test suggests the *steerability* fix (Phase 1) matters more than the
   ES objective, since even gradient-through-rollout DNA optimization fails today.

## Success / kill criteria
- Zero-shot mean Chamfer (4 held-out): 0.053 → **< 0.035**, and ES must not hurt any shape.
- Torus: hole stays open — fraction of cells with radial dist < 0.30 drops to <10%.
- Regrown ≤ 1.3× zero-shot per shape.
- Kill Phase 1 if, after ~500 steps, val zero-shot hasn't beaten v3 by ≥15% ⇒ go Phase 2
  (capacity/data), don't burn more fine-tune steps.

## Runbook (in this worktree)
```bash
cd /Users/texoport/code/mitosis-nca-v4-exp
uv sync
.venv/bin/python scripts/diag_oracle.py --ckpt runs/mitosis_3d_v3/model.pt   # phase 0 baseline
.venv/bin/python scripts/train_3d.py --run-name mitosis_3d_v4_ft --init-from runs/mitosis_3d_v3/model.pt \
  --steps 1500 --batch-size 12 --t-grow 45 --fire-rate 1.0 --max-births 12 \
  --dna-noise 0.20 --dna-swap-frac 0.20 --deep-supervision
.venv/bin/python scripts/export_web.py --ckpt runs/mitosis_3d_v4_ft/model.pt
cd web && bun install && bun run dev
```
Flags above are the proposed additions to `Train3DConfig` (Phase 0/1 implementation),
not yet present in the script.
