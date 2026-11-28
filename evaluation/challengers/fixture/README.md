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
