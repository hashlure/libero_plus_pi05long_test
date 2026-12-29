#!/usr/bin/env bash
set -euo pipefail
code="$(cd "$(dirname "$0")/.." && pwd -P)"
cd "$code"
export PLUS_HOME="${PLUS_HOME:-$code/output}"
root="$PLUS_HOME/data/plus"
export LIBERO_CONFIG_PATH="$root/config" LIBERO_TYPE=plus
export PYTHONDONTWRITEBYTECODE=1 RAY_USAGE_STATS_ENABLED=0
export PYTHONPATH="$code:$PLUS_HOME/src/RLinf${PYTHONPATH:+:$PYTHONPATH}"
py="${PYTHON:-python}"
mode="${1:-help}"
if [[ $# -gt 0 ]]; then shift; fi
case "$mode" in
  setup) exec "$py" -m plus_eval.prepare "$@" ;;
  smoke|eval) ;;
  *) echo 'Usage: bash scripts/plus.sh setup [--policy] | smoke | eval [--indices 1101] [--output DIR]' >&2; exit 2 ;;
esac
if [[ ! -f "$root/runtime.json" ]]; then
  echo 'Run bash scripts/plus.sh setup --policy first.' >&2
  exit 1
fi
export PYTHONPATH="$root/site:$PYTHONPATH"
if [[ "$(uname -s)" == Darwin ]]; then
  export MUJOCO_GL="${MUJOCO_GL:-cgl}"
else
  export MUJOCO_GL="${MUJOCO_GL:-egl}" PYOPENGL_PLATFORM="${PYOPENGL_PLATFORM:-egl}"
fi
args=(--classification "$root/task_classification.json" --output "$PLUS_HOME/runs/$mode-$(date +%Y%m%d-%H%M%S)-$$")
if [[ "$mode" == smoke ]]; then
  args+=(--smoke)
else
  args+=(--release "$PLUS_HOME/models/pi05_libero_long")
fi
exec "$py" -u -m plus_eval.evaluate "${args[@]}" "$@"
