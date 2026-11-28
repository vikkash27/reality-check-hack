# Reproducing the paired public benchmark

The freeze is commit `6c1a9d5` on `eval/flux-public-eight`. The primary and conditional confirmation seed blocks, public task order, model revisions, router hash and decision rule are in [lock.json](lock.json).

Use the provided portal ZIP with SHA-256 `8b4b75864a04e86225890f50a399d7ab43a73d20ade871b97818464fd34efeb0`, the original five-file Kazy calibration directory, a checkout of `80e0646`, and a Modal environment allowed to mount the private training volume. The parity checkout and the benchmark checkout must have the incumbent and handoff Git objects. Fetch the team's named release branches in a shallow clone. The source ZIP can be downloaded with the following command. Model weights stay on the private volume.

```sh
modal volume get -e main reality-check-flux3-pilot \
  runs/act-flux-bolt/encoder-swap01/fit/participant.zip "$SOURCE_ZIP"
export PYTHONPATH="$PWD:$PARITY_CHECKOUT"
for task in bolt_to_tray bolt_and_nut_to_fixture; do
  python -Bm evaluation.public_eight.launch "$PACK_ZIP" "$CALIBRATION" "$NEW_OUTPUT" "$task"
  python -Bm evaluation.public_eight.launch "$PACK_ZIP" "$CALIBRATION" "$NEW_OUTPUT" "$task" --source "$SOURCE_ZIP"
done
python -Bm evaluation.public_eight.compare "$NEW_OUTPUT"
PYTHONPATH=.:rc_sdk python -Bm unittest discover -s tests -p test_public_eight.py -v
```

Each invocation requires a new arm/task output path. The build verifies every incumbent file, every member of the learned archive and every overlapping module before replacing the manifest entry point and adding the frozen router. The candidate mounts the six necessary learned snapshot files alongside incumbent calibration. Both model loads must succeed. The participant only receives episode bookkeeping, instruction, six JPEGs and proprioception. After a successful controller call the router logs the episode, stage and step. The two M30 instructions sampled here are drawn from the eight pack phrases that refer to a single bolt and a tray.

The evaluator starts one fresh policy service per task. Its UID is 10001. The supervisor checks all mounted hashes and runs the organiser self-test in isolated mode before calling the unmodified practice HTTP client. The public engine runs in the same network-blocked sandbox with NVIDIA EGL. Two evaluator-only hooks observe the existing 50 ms force calculation, wrong-seat and decoy events, and terminal goal predicates. Neither hook supplies input to the participant. Journal-derived records cover every applied primitive and engine joint target. Transport fragments are concatenated and checked against the terminal step count. Compare the application and physics state-chain digests for incumbent-routed cases.

Use the scored repetitions' 60-second cumulative request cap. For cold-warmup diagnosis, the original client default is 10 seconds and the rerun used `--act-timeout 90`. The CLI's judged scoring loop explicitly overrides the default request timeout with the remaining cumulative budget. The practice report's static 90-second budget label describes the event default. The evaluator's actual invocation passes `--scenario-seconds 60`. The portal's startup-plus-warmup allowance is 1,800 seconds. The pack does not expose its production worker's individual warmup request configuration.

The separate confirmation bank requires `--bank confirmation`. Its launcher first recomputes the primary gate, and its comparison requires the same artifact identities. The official judging starts are unavailable to this evaluator.
