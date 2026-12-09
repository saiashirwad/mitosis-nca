# Experiment v5 — honest eval, then model improvements (overnight, autonomous)

Worktree: /Users/texoport/worktrees/mitosis-nca/v5-honest-eval-and-model-improvements (branch exp/v5-honest-eval-and-model-improvements, from main).
Baseline checkpoint: runs/v4_ptsG/model.pt (shipped in web/public/weights.bin). Also runs/v4_chemoB, runs/mitosis_3d_v3.
Hardware: Apple M5, MPS. An 800-step fine-tune takes ~21 min.

## Why
A Fable review found the reported v4 numbers sit at the metric's own noise floor: two independent
256-point samples of the true starfish score 0.015–0.020 weighted Chamfer vs v4's 0.018 (torus 0.024–0.026 vs 0.028).
So no model change is measurable until the eval is fixed.

## Ordered work items (each measured with the frozen bench; results appended to docs/exp_v5_log.md)
A. Ruler: scripts/bench.py — dense reference, plain Chamfer + outside-fraction + coverage, noise floor,
   multi-seed, shipped browser pipeline (encoder z -> fit_genome 600 -> 90-step rollout), held-out test set
   DISJOINT from validation, harder out-of-family test shapes. Fix bugs: val leakage (train_3d.py ~418-424),
   eval_val_zero_shot RNG reset, diag_oracle.py missing chemotaxis, eval_unseen_3d stale ES/45-step path.
B. Ablations (eval-only): no-learned-NCA physics baseline; z=0 to NCA; mean-z field init; seed inside shape.
C. Training changes, one at a time, each a run + bench:
   C1 train NCA on fitted DNAFields (cache fit_genome outputs) for half the batch;
   C2 cell death + seed inside shape;
   C3 on-the-fly + surface-sampled data, broader families;
   C4 drop/meta-learn z & field init if B shows z is unused.
D. Ship the best: export weights, mirror any dynamics change in web/ (WGSL/TS), README update.
