#!/usr/bin/env bash
# Resume the scratch-policy development cycle with explicit immutable input paths.
set -euo pipefail

: "${RC_PRACTICE_PACK:?path to verified participant pack root}"
: "${RC_TRAIN_PYTHON:?path to Python with torch, numpy and Pillow}"
: "${RC_NATIVE_PYTHON:?path to Python with the participant engine dependencies}"
: "${RC_TEACHER_RECEIPT:?path to original-300 fit.json}"
: "${RC_TEACHER_CACHE:?directory with original-300 NPZ inputs}"
: "${RC_EXPANDED_TRAIN:?path to expanded training manifest directory}"
: "${RC_FROZEN_SUITE:?path to sealed suite.json, for parent overlap check}"
: "${RC_WASHER_FAILURE:?path to v3 first-dev-failure.json}"
test "$(cat "$RC_PRACTICE_PACK/PUBLISHED_FROM")" = b19c5a62c68c830ffa174b880e1d592a42abd9bc
here="$(cd "$(dirname "$0")" && pwd)"
out="$(mkdir -p "$1" && cd "$1" && pwd)"
weight="${2:-1}"
weights="$out/weights"
source="$out/source"
pack="$RC_PRACTICE_PACK"
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1

if [ ! -s "$weights/fit.json" ]; then
    PYTHONPATH="$pack/starter/rc_sdk" "$RC_TRAIN_PYTHON" -u "$here/fit_pure.py" \
        "$RC_TEACHER_RECEIPT" "$RC_TEACHER_CACHE" "$RC_EXPANDED_TRAIN" \
        "$RC_FROZEN_SUITE" "$weights" --epochs 14 --prefix-weight "$weight" | tee "$out/fit.log"
fi
"$RC_NATIVE_PYTHON" - "$weights/fit.json" "$weight" <<'PY'
import json
from pathlib import Path
import sys

if json.loads(Path(sys.argv[1]).read_text()).get("prefix_weight", 1.) != float(sys.argv[2]):
    raise SystemExit("Existing fit uses a different training weight. Use a new output directory.")
PY

if [ ! -s "$source/manifest.json" ]; then
    mkdir -p "$source"
    cp -R "$pack/starter/scripts" "$pack/starter/examples" "$source/"
    cp "$here/pure_policy.py" "$source/"
    printf '%s\n' '{"contract":"v0","schema_version":3,"entry_point":"pure_policy:PurePolicy"}' > "$source/manifest.json"
fi
cmp "$source/pure_policy.py" "$here/pure_policy.py"
if ! grep -qx 'ALL PASS' "$out/selftest.log" 2>/dev/null; then
    (cd "$source" && HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
        RC_SDK_DIR="$pack/starter/rc_sdk" "$RC_NATIVE_PYTHON" scripts/selftest.py --weights "$weights") \
        | tee "$out/selftest.log"
fi

for layout in washer mixed tray fixture; do
    if [ ! -s "$out/development/$layout/summary.json" ]; then
        RC_SAFETY_STOP=enforce PYTHONPATH="$pack/engine:$pack/starter/rc_sdk" \
            "$RC_NATIVE_PYTHON" "$here/pure_run.py" "$weights" "$RC_WASHER_FAILURE" "$out/development" "$layout"
    fi
done
