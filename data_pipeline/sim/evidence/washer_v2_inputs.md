# Washer demonstration handoff

**DATA-MULTIWINDOW — DONE (data only).** Kazy / Codex core data lane. Input code `b6e55cb`; owned paths `data_pipeline/sim/`. The [machine-readable report](washer_v2_inputs.json) pins the capture source, local export, model calibration, public engine and input manifest.

The frozen camera-only washer controller produced four successful, exactly replayed native public-task demonstrations. Task ID remains `bolt_to_tray`; the seed-selected instructions and part are washers. There are 788 source transitions and 24 usable windows: 12 training windows from parents 12005/12007 and 12 validation windows from parents 12001/12003. All four starting three-view image sets and action sequences are distinct. Every source state hash reproduced, with quality 1.0. Scores are 99.214638 (12001) and 101.742298 (the other three).

The standard input is `data/washer-v2/fit-inputs` beneath Kazy's RealityCheck document workspace. Its `manifest.json` SHA-256 is `ec68ccb88f248b93c427513707bbde03f64c27212ec069449ddf05eab95b0309`. The 24 NPZ files total 49,264,006 bytes and remain outside Git. Each stores float32 state `[7]`, action `[16,7]`, and three uint8 RGB arrays `[17,3,108,192]`. The images bracket the 16 commanded-target increments; the seventh action channel is the absolute gripper command. Parent splits follow the existing SHA-256 rule. Normalization uses training windows only.

Reproduce with the engine's Python and the frozen export:

```sh
PYTHONDONTWRITEBYTECODE=1 "$ENGINE_PYTHON" -m data_pipeline.sim.playground \
  --seeds 12001 12003 12005 12007 --variants clean --local-export \
  --release "$WASHER_RELEASE" --engine-dir "$ENGINE_DIR" \
  --out "$NEW_EPISODES" --max-steps 420
"$ENGINE_PYTHON" -m data_pipeline.sim.playground_report \
  --data "$NEW_EPISODES" --out "$NEW_AUDIT"
"$ENGINE_PYTHON" -m training.playground_fit_data \
  --sim-root "$NEW_EPISODES" --out "$NEW_WASHER_INPUTS"
```

For the learning owner, combine the existing real/sim windows using the trainer's repeated `--input` argument. This is a handoff command; no GPU job was launched by this data task:

```sh
python -m training.playground_fit --weights-dir "$PINNED_BASE" \
  --input "$TEAM_REAL_INPUTS" --input "$TEAM_SIM_INPUTS" \
  --input "$WASHER_INPUTS" --output "$NEW_FIT_OUTPUT" --epochs 4
```

Verification passed: all 24 window hashes through the actual trainer loader, exact source state/action alignment, shapes and dtypes, source JPEG/journal hash audit, group-disjoint splits, and seven existing alignment/fit tests plus three local-export integrity tests. `git diff --check` passes. The recorder now accepts a hash-manifested local export and records its identity. The audit import and hard-coded bolt-only scope were corrected.

No official evaluation seed 1/3/5/7 or teammate tuning/evaluation seed 10001/10003/10005/10007/10009/10011 enters this batch. An interrupted 10007 recording was quarantined outside the exported root after the team's newer evaluation allocation became visible. The earlier local bolt captures reproduce existing team parents and add no claimed coverage. Team main already has a bolt/nut/real fit and a separate sampler-matched experiment; these washer inputs are the new handoff.

This batch demonstrates teacher success in four native public scenes. It does not establish learned-policy performance, hidden-task robustness, real-arm results or exact judged-image compatibility. Next ready task: the learning owner can include these inputs in a bounded comparison, while retaining the held-out washer parents.
