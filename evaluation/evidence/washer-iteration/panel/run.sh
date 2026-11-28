#!/bin/bash
set -eu
project="$(git rev-parse --show-toplevel)"
pack="${RC_PANEL_PACK:-/Users/vikkash/.codex/worktrees/436e/reality-check-hack/.local/transfer-scorecard/newest-pack/reality-check-practice}"
export RC_PANEL_PACK="$pack" RC_SAFETY_STOP=enforce RC_RENDER_OFFSAMPLES=0 PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1
export PYTHONPATH="$pack/engine:$pack/starter/rc_sdk:/Users/vikkash/.t3/projects/reality-check-hack/.local/playground/cv413"
exec "${RC_PANEL_PYTHON:-/Users/vikkash/Downloads/reality-check-practice/engine/.venv/bin/python}" "$project/evaluation/evidence/washer-iteration/panel/runner.py" "$@"
