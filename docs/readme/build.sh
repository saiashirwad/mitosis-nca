#!/usr/bin/env bash
# Rebuild the README figures: scenes/*.ts (+ data/*.json) -> *.svg.
#   ./build.sh          build every figure
#   ./build.sh check    lint the scenes instead (0 errors, 0 warnings expected)
# SVJEEZ points at a local svjeez checkout (default ~/code/svjeez).
set -euo pipefail
cd "$(dirname "$0")"

SVJEEZ="${SVJEEZ:-$HOME/code/svjeez}"
cli="$SVJEEZ/packages/svjeez/src/cli.ts"
[ -f "$cli" ] || { echo "no svjeez checkout at $SVJEEZ (set SVJEEZ=...)" >&2; exit 1; }

# Scenes import "svjeez" and "@svjeez/fonts"; link the checkout so bun can resolve them.
mkdir -p node_modules/@svjeez
ln -sfn "$SVJEEZ/packages/svjeez" node_modules/svjeez
ln -sfn "$SVJEEZ/packages/fonts" node_modules/@svjeez/fonts

run() { bun --conditions @svjeez/source "$cli" "$@"; }

for scene in hero cell pipeline; do
  if [ "${1:-}" = check ]; then
    run check "scenes/$scene.ts"
  else
    run svg "scenes/$scene.ts" --out "$scene.svg"
  fi
done
[ "${1:-}" = check ] || ls -l ./*.svg
