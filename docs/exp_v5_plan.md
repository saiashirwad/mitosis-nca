# Experiment v5 — honest eval, then model improvements (overnight, autonomous)

Worktree: /Users/texoport/worktrees/mitosis-nca/v5-honest-eval-and-model-improvements (branch exp/v5-honest-eval-and-model-improvements, from main).
Baseline checkpoint: runs/v4_ptsG/model.pt (shipped in web/public/weights.bin). Also runs/v4_chemoB, runs/mitosis_3d_v3.
Hardware: Apple M5, MPS. An 800-step fine-tune takes ~21 min.

## Outcome
- The ruler (A) showed the v4 README numbers sat at the metric's noise floor; the bench (10 shapes, noise floor, 3 seeds) is now the reference.
- Training changes (C1 fitted-field training, C2 cell death, C3 broader data, C5 more cells, C6b/C9b fine-tunes) gave no robust gain over v4_ptsG.
- Eval-only wins shipped: point-cloud field from the 256 input points (C7, no test-time fit) and the fill_attract pull (C6): 1.23x floor vs v4 1.53x, v3 1.90x.
  Mostly from the disconnected two-blobs shape; excluding it 1.19x vs 1.23x. Torus, mug, starfish are slightly worse than v4 fitted.
- Browser default (D): points mode + fill_attract, growth starts immediately; fit mode still exportable. Web port verified in headless Chrome (W2, S).
- Caveat: the bench shapes also picked the v5 settings, so the v5 numbers are optimistic. Full record: docs/exp_v5_log.md.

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


## Colab GPU jobs (scripts/colab_job.sh)

Needs the `colab` CLI (authenticated). Code goes to /content/mnca on the VM (working tree of src, scripts,
assets, pyproject.toml, uv.lock, incl. uncommitted edits, plus any `-i` files); runs land in /content/mnca/runs.
trackio is not installed on the VM (train_3d.py already falls back to no logging); `COLAB_TRACKIO=1` installs it.

```bash
# start (creates the session if missing: L4, falls back to T4; job runs detached via nohup)
scripts/colab_job.sh start -s mnca-a -r v5_C1 -i runs/v4_ptsG/model.pt [-i runs/cache/x.pt] -- \
  python scripts/train_3d.py --run-name v5_C1 --init-from runs/v4_ptsG/model.pt --steps 800 ...
scripts/colab_job.sh status -s mnca-a -r v5_C1 [-n 40]   # RUNNING / DONE exit=N, log tail, GPU util
scripts/colab_job.sh fetch  -s mnca-a -r v5_C1           # runs/v5_C1/ + runs/logs/v5_C1.log -> local runs/
scripts/colab_job.sh stop   -s mnca-a                    # always stop: idle VMs burn compute units
```
Use the same name for `-r` and train_3d's `--run-name` (fetch grabs runs/<RUN>/). For bench.py pass
`--out runs/<RUN>/bench.json`. One session = one GPU = one job at a time; use several sessions for parallel
experiments. train_3d.py picks cuda automatically. Do not rely on a session surviving a day; fetch results.
Measured speed (L4 vs M5): see docs/exp_v5_log.md "Colab timing".
