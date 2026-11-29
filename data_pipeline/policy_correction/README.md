# Student-to-expert corrections on fresh native layouts

The collector drives the native arm with the exact spatial student checkpoint
`31eff268855dec4722942cead9d76d6c57372b11b9ba2cfc2dbdb22781cf4b49`.
Its six-action calls use the measured joint state, absolute opening, instruction,
and current/goal wrist, left and right JPEG images resized to 96×54. The
collector verifies the checkpoint and inference-source hashes before use.

Only training seeds 21861200–21861203 are allowed. A handoff requires at
least 12 student steps, at least 55 mm of measured pad-midpoint descent, pad
height less than 155 mm above the grasp point, and at least 40 mm lateral
error. The student may take up to 360 steps to reach that condition. Any
part contact before handoff or a native safety violation ends the attempt.
The expert begins in the same simulator with the current commanded joint
target. It clears the misaligned approach, grasps and test-lifts the requested
part, then places and releases it. The safety witness samples every 5 ms.
A pass requires bilateral lift ≥25 mm, at most two consecutive missing
transport contacts, bilateral contact before explicit release, decoy movement
≤4 mm, and native released, at-rest success held for six steps.

## Observed outcomes

| Seed | Target | Result |
|---|---|---|
| 21861200 | M24 bolt | Did not reach the handoff condition in 360 student steps. |
| 21861201 | M24 nut | Native protective stop before handoff. |
| 21861202 | M30 bolt | Did not reach the handoff condition in 360 student steps. |
| 21861203 | M30 nut | Handoff at step 126; expert placed the nut in its matching hex pocket at native success step 472. |

The admitted student prefix descended 335.7 mm, with pad midpoint 421.9 mm
laterally from the grasp point and 154.2 mm above it at takeover. The expert
achieved a 49.46 mm bilateral test lift, continuous post-lift contact until
opening, 0.338 mm maximum bolt-distractor movement, and a 90.94 N peak
force. All 22 action windows start at or after the takeover. The 126 student
steps remain available as diagnostic context. The run supplies one corrected
trajectory; it does not measure improvement of a subsequently fitted student.

## Fit and audit artifacts

The canonical local root is `.local/policy-correction-v1/outputs`. Use
`fit/manifest.json` with an independent validation source. Its SHA-256 is
`dac73371e396e8508e41c036eae440dc84d3960b6b011d1296034f1bfbd8b571`.
Both training loaders read 567 combined windows: 22 new, 480 previous train
and 65 frozen validation. `fit/report.json` carries independently recomputed
contact, handoff and safety evidence and 158 expert-only pre-contact pose
labels. Units are world-frame metres. Each label records both pad-centre
midpoint and measured object centre, the geometric grasp target, and both
target-minus-jaw offsets. The learner input excludes the privileged geometry.

The immutable raw evidence archive is `raw-evidence.tar.gz` (SHA-256
`0a4bc1fb4f514b085df3c7d99e63b01b16bc939637318fd64a1310f0126f7d1b`).
It includes the unfiltered diagnostic journals for all four starts, requested
and actual commanded increments, pre/post commanded targets, measured state,
pre-action grasp geometry, per-step state hashes, six-camera training frames,
student calls, and the native handoff snapshot. `raw-evidence-receipt.json`
records that archive's digest. The fit report carries the same raw identity.
Certification reproduced all 21 student inputs and predicted chunks on the
admitted prefix, then compared the applied commands, measured state, geometry,
safety peaks and post-action state hashes through the physical finish.

## Reproduce locally

Run from the repository root. Use new output paths. Export the pinned
student implementation before launching; the active learning checkout may
have moved since the original run.

```sh
student_checkout=/Users/vikkash/.codex/worktrees/pure-vla/reality-check-hack
student_src=/private/tmp/rc-policy-correction-student-d05fc68
student_python=/Users/vikkash/.codex/worktrees/255d/reality-check-hack/.local/moondream/venv/bin/python
student_weights="$student_checkout/.local/pure-spatial/no-washer-fit/step-01250.pt"
prior_root=/Users/vikkash/.t3/projects/reality-check-hack/.local
validation="$prior_root/public-curriculum/stock-v1/first-read"
scorecard=/Users/vikkash/.codex/worktrees/436e/reality-check-hack/.local/transfer-scorecard
moon=/Users/vikkash/.codex/worktrees/255d/reality-check-hack/.local/moondream/panel-v4
run_dir=.local/policy-correction-v1/reproduction
mkdir -p "$student_src"
git -C "$student_checkout" archive d05fc68dd087d586caa4dd094a24f2d15d9f3bab \
  training/pure_vla/__init__.py training/pure_vla/model.py \
  training/pure_vla/spatial/__init__.py training/pure_vla/spatial/model.py \
  training/pure_vla/spatial/participant.py | tar -xf - -C "$student_src"

export RC_ENGINE_DIR="$prior_root/contestant-pack/engine"
export RC_SAFETY_STOP=enforce
"$student_python" -m data_pipeline.policy_correction.collect \
  --model-root "$student_src" --weights "$student_weights" \
  --out "$run_dir" --validation "$validation"
"$student_python" -m data_pipeline.policy_correction.certify \
  --raw "$run_dir" --out "$run_dir/fit" --model-root "$student_src" \
  --weights "$student_weights" --validation "$validation" \
  --frozen-index "$prior_root/scale-public/v1/index.json" \
  --exclude "$scorecard/suite.json" "$scorecard/confirmation-suite.json" \
  "$moon/dev/manifest.json" "$moon/final/manifest.json"
```
