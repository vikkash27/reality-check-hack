#!/usr/bin/env bash
# Run the official launcher in Docker Desktop's Linux VM, where the internal
# policy bridge is reachable. Only the trusted launcher gets the Docker socket.
set -euo pipefail
usage() {
    echo "Usage: $0 WEIGHTS_DIR [--policy-repo LOCAL_REPO] [--policy-revision REF] [--policy-subdir DIRECTORY] [official practice options]" >&2
}
if [[ $# -lt 1 || $1 == --help ]]; then
    usage
    [[ $# -gt 0 ]] && exit 0
    exit 2
fi
weights=$(cd "$1" && pwd -P)
shift
# The launcher and its Dockerfile always come from this team checkout.
repo=$(git -C "$(dirname "${BASH_SOURCE[0]}")" rev-parse --show-toplevel)
policy_repo="$repo"
policy_revision=HEAD
policy_subdir=.
explicit_revision=false
practice_args=()
while [[ $# -gt 0 ]]; do
    case "$1" in
        --policy-repo|--policy-revision|--policy-subdir)
            if [[ $# -lt 2 || -z $2 ]]; then
                usage
                exit 2
            fi
            case "$1" in
                --policy-repo) policy_repo=$2 ;;
                --policy-revision) policy_revision=$2; explicit_revision=true ;;
                --policy-subdir) policy_subdir=$2 ;;
            esac
            shift 2
            ;;
        *)
            if [[ $1 == --?* ]]; then
                # The official argparse parser accepts unique option prefixes.
                option=${1%%=*}
                for owned in --repo --weights-dir --release --work-dir; do
                    if [[ $owned == "$option"* ]]; then
                        echo "The wrapper supplies $owned. Select source with --policy-repo and --policy-revision." >&2
                        exit 2
                    fi
                done
            fi
            practice_args+=("$1")
            shift
            ;;
    esac
done
policy_repo=$(git -C "$policy_repo" rev-parse --show-toplevel)
pack="$repo/.local/contestant-pack"
if [[ ! -f "$pack/PUBLISHED_FROM" ]]; then
    echo "Import the participant pack with make pack first." >&2
    exit 2
fi
if [[ $explicit_revision == false && -n $(git -C "$policy_repo" status --porcelain) ]]; then
    echo "Commit your intended policy before running official practice." >&2
    exit 2
fi
revision=$(git -C "$policy_repo" rev-parse --verify --end-of-options "${policy_revision}^{commit}")
source_tree=$(git -C "$policy_repo" rev-parse "${revision}^{tree}")
case "/$policy_subdir/" in
    //*|*/../*|*/.git/*)
        echo "--policy-subdir must be a repository-relative directory without '..' or '.git' components." >&2
        exit 2
        ;;
esac
policy_subdir=${policy_subdir%/}
policy_tree=$source_tree
if [[ $policy_subdir != . ]]; then
    policy_tree=$(git -C "$policy_repo" rev-parse --verify "${revision}:$policy_subdir")
    if [[ $(git -C "$policy_repo" cat-file -t "$policy_tree") != tree ]]; then
        echo "--policy-subdir must name a committed directory." >&2
        exit 2
    fi
fi
if ! git -C "$policy_repo" cat-file -e "${policy_tree}:manifest.json"; then
    echo "The selected policy root must contain manifest.json." >&2
    exit 2
fi
runner_image="rc-practice-host:$(cat "$pack/PUBLISHED_FROM")"
mkdir -p "$repo/.local/runs"
run_dir=$(mktemp -d "$repo/.local/runs/practice-XXXXXXXX")
echo "Practice output: $run_dir" >&2

# An independent, shallow checkout gives the Linux runner a readable Git
# database even when the caller uses an external worktree.
git init -q "$run_dir/policy"
git -C "$run_dir/policy" fetch -q --depth=1 "$policy_repo" "$revision"
staged_commit=$revision
if [[ $policy_subdir != . ]]; then
    # A parentless commit makes the selected directory the candidate root.
    # Fixed metadata makes the same source selection reproducible.
    staged_commit=$(GIT_AUTHOR_DATE=2000-01-01T00:00:00Z GIT_COMMITTER_DATE=2000-01-01T00:00:00Z \
        GIT_AUTHOR_NAME=RealityCheck GIT_COMMITTER_NAME=RealityCheck \
        GIT_AUTHOR_EMAIL=practice@localhost GIT_COMMITTER_EMAIL=practice@localhost \
        git -C "$run_dir/policy" commit-tree "$policy_tree" <<< "Practice export of $revision:$policy_subdir")
fi
git -C "$run_dir/policy" checkout -q --detach "$staged_commit"
staged_tree=$(git -C "$run_dir/policy" rev-parse HEAD^{tree})
python3 - "$run_dir/source.json" "$policy_repo" "$revision" "$source_tree" "$policy_subdir" \
    "$policy_tree" "$staged_commit" "$staged_tree" <<'PY'
import json
import sys

keys = ("source_repository", "source_commit", "source_tree", "policy_subdir", "policy_tree",
        "staged_commit", "staged_tree")
with open(sys.argv[1], "w", encoding="utf-8") as stream:
    json.dump(dict(zip(keys, sys.argv[2:])), stream, indent=2)
    stream.write("\n")
PY
docker build -t "$runner_image" -f "$repo/infra/practice/Dockerfile" "$pack" >&2
docker run --rm --network host \
    -v /var/run/docker.sock:/var/run/docker.sock \
    -v "$run_dir:$run_dir" -v "$weights:$weights:ro" \
    -e GIT_CONFIG_COUNT=1 -e GIT_CONFIG_KEY_0=safe.directory \
    -e GIT_CONFIG_VALUE_0="$run_dir/policy" \
    "$runner_image" --repo "$run_dir/policy" --work-dir "$run_dir/work" \
    --weights-dir "$weights" --release /pack/runtime/release.json \
    --gpus none --judged --scenario-seconds 60 --journal-dir "$run_dir/journals" \
    ${practice_args[@]+"${practice_args[@]}"} \
    2> >(tee "$run_dir/practice.log" >&2) | tee "$run_dir/report.json"
