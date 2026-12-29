#!/usr/bin/env bash
set -euo pipefail
code="$(cd "$(dirname "$0")/.." && pwd -P)"
cd "$code"
export PLUS_HOME="${PLUS_HOME:-$code/output}"
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 RAY_USAGE_STATS_ENABLED=0
py="${PYTHON:-python}"
src="$PLUS_HOME/src/RLinf"
rev=5bf168133ab0cbedf44d4eb983a589874312c238
"$py" -I -B - <<'PY'
import sys
import os
from pathlib import Path
if sys.prefix == sys.base_prefix and not (
    os.environ.get("CONDA_PREFIX") == sys.prefix and os.environ.get("CONDA_DEFAULT_ENV") != "base"
):
    raise SystemExit("Activate a dedicated Python 3.11 environment first.")
if not Path(os.environ["PLUS_HOME"]).is_absolute():
    raise SystemExit("PLUS_HOME must be an absolute path")
import torch
if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
    raise SystemExit("Expected a visible NVIDIA GPU with BF16 support and CUDA PyTorch")
PY
"$py" -I -B -m pip install --no-user -r requirements.txt
# Use RLinf as an external inference dependency at the checkpoint-compatible revision.
if [[ ! -e "$src" ]]; then
  mkdir -p "$PLUS_HOME/src"
  git init -q "$src"
fi
if [[ ! -d "$src/.git" ]]; then
  echo "Expected a Git checkout at $src" >&2
  exit 1
fi
if ! git -C "$src" rev-parse --verify HEAD >/dev/null 2>&1; then
  git -C "$src" fetch --depth=1 --no-tags https://github.com/RLinf/RLinf.git "$rev"
  git -C "$src" checkout --quiet --detach "$rev"
fi
if [[ "$(git -C "$src" rev-parse HEAD)" != "$rev" ]] ||
   [[ -n "$(git -C "$src" status --porcelain -- rlinf)" ]]; then
  echo "Expected clean RLinf revision $rev in $src. Choose a different PLUS_HOME." >&2
  exit 1
fi
export PYTHONPATH="$code:$src${PYTHONPATH:+:$PYTHONPATH}"
"$py" -B - <<'PY'
import torch
from plus_eval.policy import build_model
with torch.device("meta"):
    net = build_model()
params = [p for p in net.parameters() if p.requires_grad]
if (net.action_chunk, net.action_horizon, len(params), sum(p.numel() for p in params)) != (12, 12, 198, 432853025):
    raise RuntimeError("Unexpected epoch-50 model layout")
print("RLinf policy layout verified")
PY
bash scripts/plus.sh setup --policy "$@"
