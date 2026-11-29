# H — Trained release verification

Task MOD-H, owner Vikkash. Input `1fd235abddd872ddf106e026472cf4dc8347c3a1` on `runtime/modular-integration`. Worktree branch `runtime/mod-trained-verification`. Owned paths are `tools/modular_release/` and this lane. The acceptance artifact is a verification directory tied to the exact source commit, snapshot files and published runtime digest.

## Runtime-only pilot

B’s `b-pose-pilotf-onnx` export from `rc-data:/exports/perception/b-pose-pilotf-onnx/` ran in the cached organiser v13 Linux ARM64 image with networking disabled, read-only source and weights, and writable scratch. ONNX Runtime 1.32.0 returned finite FP32 `[1,47,8400]` outputs on all six organiser public sample JPEGs, including current and goal views (75–88 ms per image). This was a CPU probe of a single smoke-only export. It gives no closed-loop or production pose result. [Runtime receipt](pilot-arm64.json).

No paid jobs were launched. Gross H reservation for this check was $0. The H ceiling is $25 including earlier H spend, with the team ceiling reviewed by the integration owner before any paid run.

## H-0223 handoff

Human owner Vikkash. Input `e58fd9e3413802536926e0d8501835111e6de7d7`. Owned the local verifier, its focused tests and this handoff. The lease returns to the integration owner at handoff. The score-gate follow-up starts from `9e1b5e7`. The earlier pilot above remains a runtime-only result.

The verifier accepts C's `modular-optical-candidate-v1` or `modular-trained-candidate-v1` receipt. Both bind every staged source and weight file. For an optical capsule the runtime probe verifies the registered provider and records actual RGB predictions during the entrant's action. Trained capsules retain both B export checks and the two traced ONNX forwards. The builder revision recorded by C/E and the separate source-only Git commit are bound through the exact file hashes.

With a completed E run, pass the preregistered bank and harness from the independent E checkout. Include E's separate candidate pin if its runner recorded one. The verifier checks the E source revision, the actual entrant and weight bytes, the sensor mode, the runner hashes, the enforced safety setting and the frozen case membership. It counts eight E public episodes on seeds 900000–900003 and 20 held-out episodes, checks the original physics and six RGB reset hashes are present, and requires at least six and four successes respectively with zero protective stops. The bank must exclude prior confirmation seeds. E and the release owner must independently retain the training/DAgger exclusion history. The runner's JSON cannot establish the human tuning history.

H's synthetic acceptance check is `python3 -m unittest tools.modular_release.test_gate tools.modular_release.test_paired_evidence`. Run from the integration checkout after merging. Use `ruff check tools/modular_release` for lint.

### Current score gate

An exact source and full weight snapshot must meet **all four** conditions before release. These are at least 6/8 on the E public panel, zero protective stops in all 28 episodes, at least 4/20 on the frozen authored panel, and a harness estimate strictly above 17.03 points at the leaderboard's published precision. The smallest passing displayed estimate is 17.04. Exact organiser self-test and public practice still follow qualification. The report records the calculation under `sensor_gate.score_estimate`.

The published contest averages four repetitions for each of two public and four hidden tasks. It weights each public task by 1 and each hidden task by 1.5, for a denominator of 8. The authored panel has one scored repetition for each of 20 distinct held-out tasks. Use the arithmetic mean of those 20 task scores, H, to estimate the mean over the four unknown official hidden tasks. The estimate is **(public task 1 mean + public task 2 mean + 6 × H) / 8**. The public means use all four E repetitions per task. This assigns 25% to public and 75% to the authored proxy. It assumes the authored distribution approximates the contest's hidden distribution. No correspondence between individual authored and hidden tasks is known. The resulting number is a harness estimate. [Participant rules, Scoring](../../../../competition/contestants/RULES.md#scoring)

Use each repetition's engine-v2 points. A completion earns 70 + Q × (5 + 10 × log₂(1200 / steps)), with precision Q on the 0–1 scale and no upper points cap. A normal incomplete rollout keeps its engine partial score, between zero inclusive and 15 exclusive. Official aggregation retains a policy failure's engine score when present, and scores a team failure without an engine score as zero. An infrastructure failure needs a replacement for the same seed. An ordinary finished rollout missing its score is unscored. H requires a full, safety-clean, numerically scored panel and rejects runtime or infrastructure failures, so it never imputes missing E evidence. Task means and the estimate use the runner's six-decimal precision before two-decimal half-up rounding for the threshold. Sources are the published pack's `engine/rc_engine/score.py` and `runner/rc_runner/scoring.py` at revision `60b22acaa2deda6b93b18d8af04e178f62a7c561`.

The 16 focused tests cover the denominator, threshold rounding, missing points, normal partial credit and completions above 100 points. A separate parity check used eight already public rows and synthetic proxy scores. The pinned organiser scorer and this estimator agreed at both six-decimal and leaderboard precision.

### Fixed paired benchmark and release authority

The release owner also reviews E's fixed benchmark comparing the exact candidate with source `753637115dd28c9a50d810723d1a7d83cf37e991` and its pinned calibration snapshot. Freeze the manifest before selection. Each arm uses the same eight public case specifications and at least 20 authored held-out case specifications, each on three distinct deterministic seeds. At the minimum size this gives 24 public plus 60 authored = 84 episodes per arm, 168 total. Each paired observation must have identical physics, all six RGB reset images and the same checks. The 8/20 sensor panel and this larger comparison are both required.

Keep the raw per-case points and report the two arms side by side with public and authored denominators, success, Q on successes, elapsed time, control steps, count of protective stops, peak contact force and failure counts. Preserve uncertainty on the paired score difference and the method used for its calculation. Require a positive estimated improvement, a positive held-out success count and zero candidate protective stops. The release owner reviews whether the improvement is clear given the observed uncertainty. Vikkash's explicit go is required before any submission regardless of the numbers.

### Runtime and practice commands

On a matched Linux amd64 host, set these inputs to the qualified capsule, its clean source-only Git checkout, an independent complete HF weight hash map and the local organiser pack. The stock self-test and loader run in the policy image with read-only source and weights and networking disabled. The practice command runs the stock self-test again and independently downloads the pinned HF revision. Its public practice panel is seeds 0–3, with the team limit of 60 cumulative /act seconds. The host needs the pack's practice environment and a running public engine.

```bash
H=tools/modular_release/gate.py
common=(--pack "$PACK" --weights "$CAPSULE/weights" --weights-hashes "$WEIGHT_HASHES"
        --repo "$ENTRANT" --commit "$GIT_SHA" --source-receipt "$CAPSULE/receipt.json"
        --platform linux/amd64 --gpus "$GPUS")
# For a trained capsule, append --pose-export "$POSE_EXPORT" --segment-export "$SEGMENT_EXPORT".
python3 "$H" verify "${common[@]}" --out "$OUT/verify"
python3 "$H" practice "${common[@]}" --engine "$PUBLIC_ENGINE" \
  --held-out "$E_COMPLETED" --release-bank "$E_BANK" --candidate-pin "$E_PIN" \
  --harness-dir "$E_HARNESS" --paired-harness-dir "$E_PAIRED_HARNESS" \
  --paired-bank "$E_FIXED_BANK" --paired-baseline "$E_BASELINE" --paired-candidate "$E_CANDIDATE" \
  --paired-report "$E_COMPARISON" --model "$HF_MODEL" --revision "$HF_SHA" --out "$OUT/practice"
```

Each output path must be new. Use the same full published HF weight tree for each new C capsule, E panel and offline mount. Only the HF client's download cache is excluded from the final downloaded-byte comparison. Leave out `--candidate-pin` only for an entrant already present in the bank. A practice run using only `--weights` can verify local public behaviour but cannot establish public snapshot identity. A technical receipt ready for human review requires exact HF practice, the eligible 28-case gate, both frozen benchmark arms and the amd64 platform. The command writes the recomputed E comparison and hashes each raw paired episode. It reports the score delta and its uncertainty for a human decision. E preregistered `fixed-paired-benchmark-84-20261129-v2.json` at SHA-256 `bab7b5fd146ea4a50f03cdc6cba4346db8800bd5a518b4e061fd02d8986c49d6` before either arm started. V2 preserves the original public anchors and all three repeats within each tray group share the same even-bolt or odd-washer variant. It supersedes the unused `f41341ad` bank. Its uncertainty procedure uses 10,000 paired, stratified case-group bootstrap draws at 95% confidence with seed 20261129. The release owner controls publication and the slot.

### Tested example at 02:26 GMT

The archived `dabd28400af0691f546f75b0effe2cf1cd3d5bd3` builder was staged privately at `/private/tmp/rc-h-dabd284-0226/entrant` as `fafce1a7121377027778245665c5113acab2358f` atop `7536371`. Its C receipt in `/private/tmp/rc-c-train03-dabd284` and independent E pin `/private/tmp/rc-e-successor-0221/core-dabd284-pin.json` agree on the full entrant source and both mounted files. The organiser source-tree digest is `sha256:aadcfc83be2c95cb932ec3f89c29c6962c9292ebdba5308e6459b4e105d4e6a8`. Packaging accepted the source and weight trees, with the stock informational numeric-format warning on calibration.npz.

The pinned organiser ARM64 image returned a valid action chunk after six optical predictions, load 0.262 s and act 0.363 s, and its loader selfcheck passed. Evidence is in `/private/tmp/rc-h-dabd284-0226/probe`. The integration lead's stock self-test ended 10 passed, ALL PASS in `/private/tmp/rc-lead-dabd284-arm64-selftest.log`. No paid H job ran. The lead reported 7/8 public and 0/20 held-out. The candidate was rejected. H did not open its sealed episodes or run an official practice.

The public model `vikkash27/reality-check-adaptive-policy@3aa6a607cc642162ffb4c6c0946070bb4abf1fed` contains five files. The evaluated capsule contained calibration.npz and config.json only. .gitattributes, ATTRIBUTION.md and README.md also exist in the HF snapshot. Subsequent entrants using that snapshot must stage, evaluate and verify all five files to establish complete-tree identity.

New user direction, 02:32 GMT. See /Users/vikkash/Documents/ChatGPT/reality-check-hack/.local/handoffs/models-first-benchmark-0232.md for models-first ordering, immediate ungated 8/20 diagnostic panels, fixed 3-seed paired benchmark vs 7536371 and mandatory human go before any submission.
