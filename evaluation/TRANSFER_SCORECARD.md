# Local transfer scorecard

Open the [Mac scorecard](http://127.0.0.1:8765/?run=local-transfer-v1). **Replay** on each episode opens its captured wrist, left and right current and goal views. Expand the episode diagnostics to see the controller's final stage and reason, wall time, action latency and safety events. [Start or restart the Mac console](MAC_PRACTICE.md#restart-from-a-team-checkout)

The scorecard averages four repetitions per task. The two supplied public tasks each have weight 1. The four authored held-out families each have weight 1.5. The stock runner computes the weighted mean of those six task scores. The four authored families are shorter-bolt selection, nut-before-bolt ordering with a size distractor, a washer over a standing bolt, and a washer followed by a bolt on the same fixture bore. Official hidden-task scores are available from EngineExchange.

The evaluation-only manifest stays in `.local/transfer-scorecard/suite.json`. Its SHA-256 is `80d8c4614fbb4e3c2610edb6275604d9fcca885cdb40710de58c5da677dae94d`. The 24 distinct seeds are fixed before scored execution, with one independent reset per room per family. The manifest, seeded layouts and ground-truth labels stay with the evaluator. The participant process sees the real instruction, six cameras and proprioception through the supplied SDK. The four authored tasks send anonymous wire IDs. Preserve the manifest privately for a paired candidate comparison.

A second evaluator-only manifest reserves 24 fresh confirmation seeds with zero overlap. Its SHA-256 is `41e90ee0750ed7f04a742c0338638196234cd4a8a3a7aad7095b865b0c87bab1`. Keep these scenes out of tuning and training. For a new trained candidate, require 8/8 public completions, record held-out completions per family and compare the native weighted points, safety and act timing on matched confirmation resets. Keep the candidate and incumbent source and checkpoint revisions immutable.

The stock engine is pinned at `b19c5a62c68c830ffa174b880e1d592a42abd9bc`, the official controller at `c11228afb56e525935cc41873a57bb8172a947c1` and the calibration at `vikkash27/reality-check-adaptive-policy@3aa6a607cc642162ffb4c6c0946070bb4abf1fed`. The source and weights are staged separately from the evaluator inputs. The runner uses the public variation profile, three cameras, a 1,200-step horizon at 20 Hz and a 60-second cumulative HTTP `/act` cap per repetition. It records physics and observation hashes from two matching resets, plus the applied state chain. Camera hashes are renderer-specific.

The benchmark measures force, momentum and power in the official scoring mode. The diagnostic records the first applied step that crossed the optional dynamic limits and would trigger a stop in enforcement mode. Any protective stop that actually ends the scored run is shown separately. The arm's always-on protections stay active. Timing covers real policy HTTP requests after three untimed warmup calls. The Modal run uses Linux AMD64 CPU and Mesa software rendering, with no graphics or inference GPU reserved.

## Reproduce or run a challenger

Use a new output directory every time. From the team checkout, set these paths after importing the participant pack and preparing a Python 3.11 or newer environment with the native engine and runner dependencies. Use Python 3.11 for the Modal launcher to match the Modal image.

```sh
root="$PWD/.local/transfer-scorecard"
suite="$root/suite.json"
pack="$root/newest-pack/reality-check-practice"
code=/absolute/path/to/checkouts/with/the/pinned/commit
weights="$root/snapshot"
archive=/absolute/path/to/the-b19c5a6-participant-pack.zip
macpy=/absolute/path/to/python-with-engine-and-runner-dependencies
```

The scoped reachability audit uses stock goals, physics contacts and scoring. It checks staged success and kinematic approach waypoints on all 24 seeds. It does not drive a full manipulation sequence.

```sh
MUJOCO_GL=cgl "$macpy" -m evaluation.transfer_scorecard.reachability \
  --suite "$suite" --pack "$pack" --output "$root/reachability-repeat.json"
```

Run the same scorer on the Mac before pushing a candidate. Use `--case 1` for one smoke episode or omit the flag for all 24. Set `--revision`, `--weights-repo` and `--weights-revision` to test another local checkpoint. Supply the matching weights directory and install any candidate-specific native dependencies in the operator-owned environment.

```sh
"$macpy" -m evaluation.transfer_scorecard.native --suite "$suite" \
  --pack "$pack" --repo "$code" --weights "$weights" --parallel 2 \
  --output "$root/mac-repeat"
```

The Modal launcher verifies private-volume transfer before dispatch. It uses one container per repetition, copies the pinned source and calibration from the trusted local inputs, and validates their hashes in each worker. The evaluator writes its result JSON and compressed camera journal under a unique per-repetition directory on the private volume. The laptop downloads and verifies those artifacts after completion. Use `--parallel 24` where your workspace quota permits.

```sh
uv venv --python 3.11 "$root/modal-env"
uv pip install --python "$root/modal-env/bin/python" modal==1.5.5
"$root/modal-env/bin/python" -m evaluation.transfer_scorecard.launch \
  --suite "$suite" --archive "$archive" --repo "$code" --weights "$weights" \
  --parallel 24 --cpus 4 --volume rc-local-transfer-eval --output "$root/modal-repeat"
```

Collect a complete run on the Mac. An incomplete or mismatched bank refuses to publish a final estimate. Use a new `--id` to keep comparison runs side by side.

```sh
"$macpy" -m evaluation.transfer_scorecard.collect --suite "$suite" \
  --pack "$pack" --run "$root/modal-repeat" --id local-transfer-repeat
```

The collector verifies compressed camera journal checksums, the exact 24 case identities and every applied physics state-chain digest. It then calls the organiser's aggregate scorer. The verified report and its frames stay on loopback and can be opened through `http://127.0.0.1:8765/?run=local-transfer-repeat`. Match engine, seed and reset hashes before using a paired delta. Keep Mac and Modal results labelled with their actual rendering and runtime settings.
