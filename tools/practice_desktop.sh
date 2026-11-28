#!/usr/bin/env bash
# Run the official launcher in Docker Desktop's Linux VM, where the internal
# policy bridge is reachable. Only the trusted launcher gets the Docker socket.
set -euo pipefail
if [[ $# -lt 1 ]]; then
    echo "Usage: $0 WEIGHTS_DIR [official practice options]" >&2
    exit 2
fi
weights=$(cd "$1" && pwd -P)
shift
repo=$(git rev-parse --show-toplevel)
pack="$repo/.local/contestant-pack"
if [[ ! -f "$pack/PUBLISHED_FROM" ]]; then
    echo "Import the participant pack with make pack first." >&2
    exit 2
fi
if [[ -n $(git -C "$repo" status --porcelain) ]]; then
    echo "Commit your intended policy before running official practice." >&2
    exit 2
fi
revision=$(git -C "$repo" rev-parse HEAD)
runner_image="rc-practice-host:$(cat "$pack/PUBLISHED_FROM")"
mkdir -p "$repo/.local/runs"
run_dir=$(mktemp -d "$repo/.local/runs/practice-XXXXXXXX")
echo "Practice output: $run_dir" >&2

# An independent, shallow checkout gives the Linux runner a readable Git
# database even when the caller uses an external worktree.
git init -q "$run_dir/policy"
git -C "$run_dir/policy" fetch -q --depth=1 "$repo" "$revision"
git -C "$run_dir/policy" checkout -q --detach FETCH_HEAD
docker build -t "$runner_image" -f "$repo/infra/practice/Dockerfile" "$pack" >&2
docker run --rm --network host \
    -v /var/run/docker.sock:/var/run/docker.sock \
    -v "$run_dir:$run_dir" -v "$weights:$weights:ro" \
    -e GIT_CONFIG_COUNT=1 -e GIT_CONFIG_KEY_0=safe.directory \
    -e GIT_CONFIG_VALUE_0="$run_dir/policy" \
    "$runner_image" --repo "$run_dir/policy" --work-dir "$run_dir/work" \
    --weights-dir "$weights" --release /pack/runtime/release.json \
    --gpus none --judged --scenario-seconds 60 --journal-dir "$run_dir/journals" "$@" \
    2> >(tee "$run_dir/practice.log" >&2) | tee "$run_dir/report.json"
