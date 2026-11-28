#!/bin/bash
set -eu
root="$(git rev-parse --show-toplevel)"
reference="/Users/vikkash/.codex/worktrees/436e/reality-check-hack"
pack="$reference/.local/transfer-scorecard/newest-pack/reality-check-practice"
export RC_SAFETY_STOP=enforce RC_RENDER_OFFSAMPLES=0 PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
export RC_TRANSFER_NATIVE_POLICY_DEPS="/Users/vikkash/.t3/projects/reality-check-hack/.local/playground/cv413"
runner_dependencies="/Users/vikkash/.t3/projects/reality-check-hack/.local/contestant-pack/runner/.venv/lib/python3.11/site-packages"
export PYTHONPATH="$pack/engine:$pack/runner:$pack/starter/rc_sdk:$RC_TRANSFER_NATIVE_POLICY_DEPS:$runner_dependencies"
if [ "${2:-fixture}" = "recovery-fixture" ]; then
  export RC_PANEL_POLICY_PYTHON="/Users/vikkash/.t3/projects/reality-check-hack/.local/playground/goal-cpu-env/bin/python"
fi
exec /Users/vikkash/Downloads/reality-check-practice/engine/.venv/bin/python "$root/evaluation/evidence/washer-iteration/runtime/http_trials.py" "$reference/evaluation/transfer_scorecard/worker.py" "$pack" "$root/.local/washer-iteration/runtime/${2:-fixture}" "$root/.local/release-2310/pure-dev-v1" "$root/.local/washer-iteration/runtime/${1:-http-v1}"
