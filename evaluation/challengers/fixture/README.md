# Camera-guided fixture challenger

Export the candidate with `python3 -m evaluation.challengers.fixture.export /tmp/fixture-source` from a checkout with Kazy's pinned release cached. Mount the release calibration at `/weights`. The entry point is `fixture.policy:FixturePolicy`. It uses the public observation and issues bounded commanded-target increments. The root submission manifest still selects the team's existing policy.

| Native full-length run | Episodes completed | Mean engine score |
|---|---:|---:|
| Fixture, development seeds 0–3, requested order | 3/4 | 57.15 |
| Fixture, same four layouts, nut first | 3/4 | 57.42 |
| Fixture, fresh seeds 64–71, requested order | 7/8 | 68.48 |
| Tray, seeds 0–3, delegated to original hybrid | 3/4 | 74.08 |

The two orders had identical development completion. The default preserves the instruction order. On seed 3, the nut seated but the larger distractor entered the M16 bore and zeroed the episode. On 71, the smaller bolt seated and the nut ended 6.73 mm from its seat reference, scoring 9.57. A per-step replay showed the nut first seated at step 235 and lost that placement at step 473 during the bolt lay-down. [Paired camera review](../../encord_review/README.md) Each row is an independent native Mac experiment. The current candidate has no official portal score. These fresh fixture seeds were run after freezing the subskills.

The official offline contract self-test completed 10/10 on the local ARM64 v13 image with real calibration. Judging uses AMD64. See the [self-test](evidence/arm64-selftest.txt), [development](evidence/full-v3-requested.json), [alternative ordering](evidence/full-v3-nutfirst.json), [fresh fixture episodes](evidence/full-v3-fresh.json), [tray episodes](evidence/full-v3-tray.json) and [native tray control](evidence/frozen-tray-matched.json). Each JSON includes SHA-256s of the staged source files and initial-state and action hashes. Stage changes omit intermediate evaluator snapshots in this compact copy. Camera diagnostics and small-bolt and nut isolation results are in their respective evidence directories.

Run with the native participant engine environment and the checkout's OpenCV dependency.

```sh
export PYTHONPATH=".:rc_sdk:.local/playground/cv413"
ENGINE_PYTHON="$HOME/Downloads/reality-check-practice/engine/.venv/bin/python"
"$ENGINE_PYTHON" -m evaluation.challengers.fixture.benchmark \
    --seeds 64 65 66 67 68 69 70 71 --out /tmp/fixture-fresh.json
```

Use a fresh output path. Add `--task bolt_to_tray` for the tray and `--baseline` for a frozen hybrid control in the same renderer. The native harness measures the stock engine scorer, including release, rest, decoys and the sustained two-part hold. It omits HTTP transport. The frozen GPU bank uses a different rendering environment.

## Guarded regrasp and new Rerun recordings

The optional `--guarded` export selects a clearance-aware lay-down if the nut was already placed and checks bolt identity on the other order. Both branches use the camera observations and skill history. The original policy remains the default export.

On the 12 earlier cases the combined candidate completed 12/12. Those cases informed its design. We froze the controller and ran seeds 781–796 as a separate paired comparison. The candidate completed **11/16** versus **10/16** with the original, and mean score rose from 52.04 to 56.04. Seed 783 gained 65.61 points; seed 795 lost 1.57 points without changing completion. The other 14 episodes had identical action sequences. This comparison concerns one public task and cannot establish performance on a hidden family. [Original](evidence/frozen-unseen.json) · [Guarded](evidence/composed-unseen.json) · [Development recheck](evidence/composed-recheck.json)

Record a new run using the same controls and cameras the policy actually received. The journal directory and report must be new paths. The resulting recording shows each available camera image at its original observation step. The timeline includes joint targets as incremental commands, measured motion and gripper state.

```sh
export PYTHONPATH=".:rc_sdk:.local/playground/cv413"
ENGINE_PYTHON="$HOME/Downloads/reality-check-practice/engine/.venv/bin/python"
"$ENGINE_PYTHON" -m evaluation.challengers.fixture.benchmark --guarded \
  --seeds 783 795 --out .local/fixture-review.json --journal-dir .local/fixture-review
uv run --no-project --python 3.12 --with rerun-sdk python -m evaluation.rerun_journal \
  .local/fixture-review --out .local/fixture-review.rrd
uv run --no-project --python 3.12 --with rerun-sdk rerun .local/fixture-review.rrd
```

## Native promotion bank

On the 32 predeclared seeds 100–131 for each public task (128 independent native episodes across both policies), guarded fixtures completed **23/32** versus **22/32** for the original fixture controller. Average fixture score rose from 55.11 to 57.66. Seeds 107 and 114 gained completion and seed 131 lost completion. Twenty-seven fixture action sequences matched exactly. Tray control produced identical actions in every pair, completed **13/32**, and averaged 40.66. The candidate's mean across public tasks was 49.16. All 64 initial-state hashes matched between the two candidates. This native test uses the official task dynamics and scoring with Mac rendering; it does not measure the hosted judging environment or hidden tasks. [Per-episode evidence](evidence/promotion-native.json)
