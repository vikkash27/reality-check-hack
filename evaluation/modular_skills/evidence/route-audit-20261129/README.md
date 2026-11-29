# Run 205 held-out routing evidence

The [lane report](../../../../docs/team/modular/lanes/AUDIT/CONTEXT.md) gives the source findings, case-by-case routing and first-smoke estimate. The source was bit-for-bit identical to all 50 blobs in Git `753637115dd28c9a50d810723d1a7d83cf37e991`. The input harness was Git `c6fae33c0eb2edd7122ca5a9a8aa9c29744939e8`. The `run.json` records list source, calibration, SDK, harness and pack hashes.

## Reproduce isolated full-horizon evaluation

Run from the repository in a native macOS login session with a working CoreGraphics context. `runner_python` is the Python with the organiser engine dependencies. `entrant_python` is the separate interpreter that carries OpenCV into the isolated subprocess. Set `output` to a fresh directory. The five named rows are marked `v1_split=held_out` in `configs/modular_coverage/manifest.json`.

```sh
pack=/Users/vikkash/.codex/worktrees/modular-integration/reality-check-hack/.local/contestant-pack
runner_python=/Users/vikkash/Downloads/reality-check-practice/engine/.venv/bin/python
entrant_python=/private/tmp/c-expert-lerobot/bin/python
cv2_path=/Users/vikkash/.cache/uv/archive-v0/xwvmz3jdqftkQW-q
exported_source=/private/tmp/rc-skills-v2-candidate
calibration=/private/tmp/rc-d-coverage/hf-3aa6a60
audit=evaluation/modular_skills/evidence/route-audit-20261129
output=$(mktemp -d /private/tmp/rc-route-audit-repro.XXXXXXXX)

run_panel() {
  panel=$1
  shift
  PYTHONPATH="$cv2_path" "$runner_python" -m evaluation.modular_skills.coverage \
    --engine "$pack/engine" --sdk-path "$pack/starter/rc_sdk" \
    --policy "$exported_source" --weights "$calibration" --policy-python "$entrant_python" \
    --controller-revision 753637115dd28c9a50d810723d1a7d83cf37e991 \
    --task ours_washer_on_b24 --task ours_pocket_n24 --task ours_n24_n36 \
    --task ours_b16_n24_ord_n --task ours_tray_n36_hole_b24 \
    --seeds "$@" --cap 1200 --workers 2 --out "$output/$panel"
}
run_panel seed900000 900000
run_panel seeds900001-900003 900001 900002 900003
```

## Reproduce diagnostic replay

`trace.py` reuses the evaluator's `run_case` loop in a separate local process and captures the exact entrant diagnostics and action counts at the observation-only boundary. It changes the transport only for this diagnostic run. `episodes.jsonl` from the isolated CLI is the reference for outcomes and timing. The first-action qualifier probe uses the official public fixture observation at reset and substitutes only instruction text. It sends no command to physics.

```sh
replay_panel() {
  panel=$1
  PYTHONPATH="$PWD:$cv2_path" "$runner_python" "$audit/trace.py" \
    --engine "$pack/engine" --sdk-path "$pack/starter/rc_sdk" \
    --source "$exported_source" --weights "$calibration" \
    --reference "$output/$panel/episodes.jsonl" --out "$output/$panel-trace"
}
replay_panel seed900000
replay_panel seeds900001-900003

PYTHONPATH="$PWD:$cv2_path" "$runner_python" "$audit/qualifier_probe.py" \
  --engine "$pack/engine" --sdk-path "$pack/starter/rc_sdk" \
  --source "$exported_source" --weights "$calibration" > "$output/qualifier-probe.json"

jq -e -s 'length == 5 and all(.[]; .isolated_parity | all)' "$output/seed900000-trace/trace.jsonl"
jq -e -s 'length == 15 and all(.[]; .isolated_parity | all)' "$output/seeds900001-900003-trace/trace.jsonl"
```
