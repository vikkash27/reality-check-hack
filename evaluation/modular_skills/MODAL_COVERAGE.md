# Modal CPU evaluation

Use the pinned organiser practice pack and frozen exports. The launcher runs locally with Modal CLI 1.5.5. It uploads only the evaluator inputs and the mounted policy source and weights. CPU workers disable outbound network. The policy subprocess receives the existing restricted observation packet, with the three current and goal camera views. Only the two public practice episodes receive an official task identifier.

```sh
export RC_E_PACK=/absolute/path/to/contestant-pack
export RC_E_POLICY=/absolute/path/to/frozen/participant
export RC_E_WEIGHTS=/absolute/path/to/frozen/weights
modal run --detach --profile vikkash27 --env main \
  -m evaluation.modular_skills.coverage_modal::launch \
  --run-id frozen-build-unique-id --revision EXACT_SOURCE_SHA \
  --stage full --max-spend-usd 19.00 \
  --trained-receipt /absolute/path/to/frozen/receipt.json \
  --receipt /absolute/path/to/job-receipt.json
```

For learned builds the trained receipt checks both production descriptors and every source and weight file against the frozen export. Both exact checkpoint proofs must cover all certified validation images. Segmentation mask mAP50 must exceed 0.70 and fixture pose keypoint mAP50 must exceed 0.60. Omit that argument for archived comparison references.

Record the printed app ID, function call ID and Volume prefix. The detached coordinator schedules at most 64 concurrent two-vCPU cases. Each attempt reserves 300 seconds and 4 GiB. Each case can retry twice and returns an existing committed row unchanged. Check the current shared spend plus outstanding reservations before launching. The local cap checks the configured lane allowance and batch reservation. It does not query live account billing. The complete 576-case reservation is about $18.25 at the recorded rates before image-building and storage costs.

`full` queues public 2×4 and the five priority held-out combinations ×4 before the rest of the 20 held-out ×8. The 51 training combinations ×8 follow. Use `priority` or `held-out` for a staged launch if needed. Resume with the same run ID and immutable inputs after the previous call has ended. The coordinator skips committed cases. A changed queue or retry wrapper is recorded on the attempt receipt without rewriting the original run identity. New policy, scoring harness, assets or case identities require a new run ID. Optional `--imports` accepts comma-separated local harness result directories. It validates controller, exact weight files, pack, protocol, cap, and case selection. Imported rows retain their native provenance. After the original call is terminal, use `--carry-over` with a local read-only copy of its durable directory to move an unchanged run to the dedicated Volume. This validates the entire frozen input identity and queues only missing case files.

New trained jobs write exclusively to the dedicated `rc-eval-coverage` Volume. The two historical reference launches keep their existing `rc-data` records.

Every case commits its own result under `rc-eval-coverage:/evaluation/modular-skills/RUN_ID/episodes/PANEL/TASK/SEED.json`. The coordinator writes its own receipt under `launches/FUNCTION_CALL_ID.json`, including infrastructure failures. An absent case file remains a missing result. Panel completeness distinguishes committed rows, pending cases, exhausted infrastructure failures and cases without a known terminal receipt. For a snapshot or comparison:

```sh
modal volume get --profile vikkash27 --env main rc-eval-coverage \
  /evaluation/modular-skills/RUN_ID /absolute/path/to/evidence
python -m evaluation.modular_skills.coverage_batch /absolute/path/to/evidence/RUN_ID \
  --compare /absolute/path/to/evidence/BASELINE_ID
```

Read the public, held-out and training counts with their attempted and scheduled denominators. Precision averages use successful cases only. Physics step averages include a separate successful-case measure. The report includes clamp counts, protective stops, peak TCP force above 120 N, end reasons and zero-motion diagnostics. Candidate policy phase instrumentation is opt-in via `RC_E_TRACE=1` in the evaluator subprocess. Each `RC_PHASE ` JSON message uses the candidate's observed step and phase. The reported watchdog or stop-request step differs from the organiser terminal physics step. A policy that issues holds after its watchdog can still reach the evaluator's 1,200-step cap.

Strict pairing requires identical reset state, room, instruction, target part variants and all six reset JPEG hashes. A native macOS row and a Modal OSMesa row can be valid measurements of the same frozen source while differing in rendered pixels. The report excludes their strict comparison when the reset hashes differ and preserves the result provenance in each row.

## Exact-pose controller diagnostic

This optional local diagnostic uses only the 20 authored held-out combinations and seed 900000. It tests controller execution with exact evaluator-supplied scene geometry. Keep its source, results and injected observations outside entrant packages. It does not qualify a learned release.

Prepare a frozen repository-shaped generic source tree containing the `evaluation/challengers/modular_scripted/` package and its pinned release `kinematics.py`. Use a local environment with the organiser engine dependencies, NumPy and OpenCV.

```sh
python -m evaluation.modular_skills.exact_pose_diagnostic \
  --pack /absolute/path/to/contestant-pack \
  --source /absolute/path/to/frozen-generic-source \
  --revision EXACT_SOURCE_OR_TRIAL_ID \
  --out /absolute/path/to/exact-pose-results --workers 6
```

Each case uses exact fixture registration, signed source axis or yaw, target assignment and live projected centres in a common UR-base frame. Ordinary controller skills, guard, physical motion, force limits and organiser scorer remain active. The row includes policy stop and terminal physics step, first failure category, safety limits and measured scorer-goal errors. Add `--trace-motion` for full tool-target, actual-joint, gripper and part-motion diagnostics. Repeated `--task` selects a small matched subset for diagnosis.
