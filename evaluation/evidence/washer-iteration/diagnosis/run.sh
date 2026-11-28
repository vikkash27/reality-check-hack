#!/usr/bin/env bash
set -euo pipefail
project="$(git rev-parse --show-toplevel)"
pack="${RC_DIAG_PACK:-/Users/vikkash/.codex/worktrees/436e/reality-check-hack/.local/transfer-scorecard/newest-pack/reality-check-practice}"
geometry="$project/.local/day2-camera-binding-20261128/arms-v1/challenger"
export RC_ENGINE_DIR="$pack/engine"
export RC_GEOMETRY_WEIGHTS="$project/.local/day2-camera-binding-20261128/hf-adaptive-v1"
export RC_RENDER_OFFSAMPLES=0 PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
export PYTHONPATH="$geometry:$pack/engine:$pack/starter/rc_sdk:/Users/vikkash/.t3/projects/reality-check-hack/.local/playground/cv413"
cd "$project"
exec /Users/vikkash/Downloads/reality-check-practice/engine/.venv/bin/python evaluation/evidence/washer-iteration/diagnosis/probe.py --replay
