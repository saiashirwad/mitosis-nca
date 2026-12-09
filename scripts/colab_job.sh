#!/usr/bin/env bash
# Run training jobs on a Colab GPU VM via the `colab` CLI.  See docs/exp_v5_plan.md ("Colab").
#   scripts/colab_job.sh start  -s SESSION -r RUN [-i FILE]... [-g L4|T4] -- TRAIN_CMD...
#   scripts/colab_job.sh status -s SESSION -r RUN [-n LINES]
#   scripts/colab_job.sh fetch  -s SESSION -r RUN     # runs/<RUN>/ + log -> local runs/
#   scripts/colab_job.sh stop   -s SESSION
# Code lives in /content/mnca on the VM (same layout as the repo); runs/ is /content/mnca/runs.
# TRAIN_CMD is run from /content/mnca with python = the VM's python.  -i FILE (repeatable) is a
# repo-relative file (init checkpoint, runs/cache/*.pt) uploaded to the same path on the VM.
# Env: COLAB_TRACKIO=1 installs trackio on the VM (default: skipped; train_3d.py runs without it).
set -euo pipefail
cd "$(dirname "$0")/.."
ROOT=/content/mnca
cmd=${1:-}; shift || true
sess=""; run=""; gpu=L4; lines=40; extra=()
while [[ $# -gt 0 ]]; do
  case "$1" in
    -s) sess=$2; shift 2;;  -r) run=$2; shift 2;;  -g) gpu=$2; shift 2;;
    -n) lines=$2; shift 2;; -i) extra+=("$2"); shift 2;;
    --) shift; break;;
    *) echo "unknown arg $1" >&2; exit 2;;
  esac
done
[[ -n "$sess" ]] || { echo "need -s SESSION" >&2; exit 2; }
vm() { colab ssh -s "$sess" -- "$@" </dev/null; }
vmsh() { colab ssh -s "$sess" -- bash; }   # script on stdin
need_run() { [[ -n "$run" ]] || { echo "need -r RUN" >&2; exit 2; }; }

case "$cmd" in
start)
  need_run
  [[ $# -gt 0 ]] || { echo "need -- TRAIN_CMD" >&2; exit 2; }
  tmp=$(mktemp -d)
  if ! colab sessions 2>/dev/null | grep -q "^\[$sess\]"; then
    colab new -s "$sess" --gpu "$gpu" || { echo "$gpu failed, trying T4" >&2; colab new -s "$sess" --gpu T4; }
  fi
  # code: working tree (incl. uncommitted + untracked) of src scripts assets + project files
  COPYFILE_DISABLE=1 tar --no-xattrs -czf "$tmp/code.tgz" --exclude __pycache__ --exclude '*.pyc' \
    src scripts assets pyproject.toml uv.lock "${extra[@]}"
  printf '%s\n' "cd $ROOT" "export PYTHONPATH=$ROOT/src PYTHONUNBUFFERED=1" "$*" > "$tmp/job.sh"
  du -h "$tmp/code.tgz" | cut -f1 | sed 's/^/uploading /'
  colab upload -s "$sess" "$tmp/code.tgz" /content/code.tgz
  colab upload -s "$sess" "$tmp/job.sh" /content/job_$run.sh
  {
    echo "set -e; mkdir -p $ROOT/runs/logs; cd $ROOT; tar xzf /content/code.tgz"
    echo "pip list 2>/dev/null | grep -qi '^tyro ' || pip install -q tyro"
    echo "python -c 'import matplotlib' 2>/dev/null || pip install -q matplotlib"
    [[ "${COLAB_TRACKIO:-0}" == 1 ]] && echo "pip install -q trackio" || true
    echo "rm -f runs/logs/$run.exit"
    echo "nohup bash -c 'bash /content/job_$run.sh; echo \$? > $ROOT/runs/logs/$run.exit' > $ROOT/runs/logs/$run.log 2>&1 < /dev/null &"
    echo "sleep 1; echo started $run"
  } | vmsh
  rm -rf "$tmp";;
status)
  need_run
  vm bash -c "cd $ROOT/runs/logs; if [ -f $run.exit ]; then echo \"DONE exit=\$(cat $run.exit)\"; \
    elif pgrep -f job_$run.sh >/dev/null; then echo RUNNING; else echo 'NOT RUNNING (no exit file)'; fi; \
    tail -n $lines $run.log | cut -c1-300; nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader";;
fetch)
  need_run
  tmp=$(mktemp -d); mkdir -p runs/logs
  vm bash -c "cd $ROOT/runs && tar czf /content/out_$run.tgz logs/$run.* $run 2>/dev/null; ls -la /content/out_$run.tgz"
  colab download -s "$sess" /content/out_$run.tgz "$tmp/out.tgz"
  tar xzf "$tmp/out.tgz" -C runs && rm -rf "$tmp"
  echo "fetched -> runs/$run/ and runs/logs/$run.log"; ls runs/$run 2>/dev/null || true;;
stop)
  colab stop -s "$sess";;
*) sed -n 2,10p "$0"; exit 2;;
esac
