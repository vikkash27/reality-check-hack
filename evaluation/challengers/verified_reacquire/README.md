# DEX-10 autonomous grasp recovery

**The challenger recovered 4 of 5 forced bolt misses. The frozen policy recovered 0 of 5.** Both bolt parents first run after the executable was frozen recovered. On one of the five, a partly displaced bolt produced insufficient source evidence and the challenger held. The improvement applies to pickup of a lying grey M30 bolt on the tray route.

The experiment covered 20 matched conditions on seven parent layouts, 40 terminal MuJoCo episodes. The challenger completed 13/20 and the baseline completed 9/20. All nine baseline successes were preserved. These conditions deliberately overrepresent failed grasps and do not estimate a competition completion rate.

| Matched condition | Pairs | Frozen successes | Challenger successes |
|---|---:|---:|---:|
| Clean tray, five bolts and one washer | 6 | 5 | 5 |
| Forced bolt miss, original development parent | 1 | 0 | 1 |
| Forced bolt miss, two initial fresh parents | 2 | 0 | 1 |
| Forced bolt miss, two untouched parents after freeze | 2 | 0 | 2 |
| Forced washer miss | 1 | 1 | 1 |
| Forced miss with obscured side camera, five bolts and one washer | 6 | 1 | 1 |
| Already seated washer | 1 | 1 | 1 |
| Two-part public fixture regression | 1 | 1 | 1 |

## What the controller saw

At reset, the tray executor retains pixels of the single goal-changing component close to its selected source in the fixed right camera. It excludes sources near the destination. After wrist refinement, closure and a measured rise of at least 75 mm, it checks the same source pixels against both their initial appearance and the goal background. A gripper opening of at most 0.13 together with at least 63% source agreement authorizes one additional local retry. The existing executor opens, refines the target again with the wrist camera and closes. Its commanded joint target stays continuous across the handover.

On the original development parent, the palm rose 158 mm, opening measured 0.073 and 94% of source pixels still matched. The policy selected retry at step 108. The simulator recorded zero object contacts before the retry, followed by 102 contact steps and a 155 mm contact lift. At the second lift, the gripper measured 0.255 and source agreement fell to zero. The bolt finished released in the tray at step 280, scoring 96.00. The historical assisted pilot issued its retry from outside the policy at step 114.

| Bolt miss parent | Room | Source agreement | Challenger decision step | Contact lift after retry | Terminal steps | Frozen / challenger score |
|---|---|---:|---:|---:|---:|---:|
| 861400, original | Office | 94% | 108 | 155 mm | 280 | 0 / 96.00 |
| 934216 | Workshop | 56% | 150, hold | — | 1200 | 0 / 0 |
| 934218 | Industrial bay | 99% | 114 | 154 mm | 303 | 0 / 94.86 |
| 935604, post-freeze | Real cell render | 99% | 114 | 155 mm | 304 | 0 / 94.81 |
| 935606, post-freeze | Workshop | 77% | 108 | 155 mm | 279 | 0 / 96.05 |

All four recovered bolts had zero pre-retry contacts and zero second-lift source agreement. Both policies also missed the final placement on the clean 934216 layout despite grasping and transporting the bolt. The overlay checks pickup only.

## Controls and terminal accounting

The harness applied the pilot's forced-open intervention to the first close and early lift, after the policy had returned each command. That affected 36 bolt ticks or 42 washer ticks. For the ambiguity condition it also replaced the current right-camera JPEG with a constant grey frame during lift and transfer. The wrist and left camera continued to show the scene. The policy received ordinary HTTP observation envelopes, with identical opaque identifiers across cases. Only the evaluator used seeds, simulator state, stage-based fault injection, contacts, goal scores and stop flags. The two post-freeze parents were declared at team commit `f2fbe67` after the executable commit. The other tray parents were also used during development of the camera-obscuration check.

- All six clean tray pairs, the seated control, the fixture control and all washer conditions produced identical command streams between versions. The washer's existing wrist-refined retry already recovered its forced miss, including with the right camera obscured.
- On all five obscured-camera bolt misses the challenger held after the first grasp attempt. All five reached the step limit. The additional hold on 934216's visible miss also reached that limit.
- The already seated washer moved less than one micrometre before the engine confirmed success after six steps. In the fixture control, the small bolt met its goal for six consecutive ticks by step 669. It stayed seated while the arm placed the nut. Its maximum subsequent drift was 0.105 mm, with fixture success at step 1108.
- Frozen and challenger made 23 and 27 close attempts respectively. Both recorded zero wrong-part contacts, zero wrong-part moves above 10 mm and zero closes whose nearest part was a nongoal within 40 mm. The fixture close records identify the small bolt twice and then the nut. No task reported a decoy violation.
- Challenger terminals comprised 13 successes and seven step limits. Baseline terminals comprised nine successes and eleven step limits. Both recorded zero protective stops and zero request-budget overruns. Pack safety-box, joint and flange-speed checks ran on the physics steps. Force, momentum and power used the pack's measure mode.
- Cumulative loopback HTTP time per episode peaked at 0.675 s for the challenger and 0.636 s for the baseline, against the 90 s event budget and 60 s team gate. Totals across the final panel were 4.67 s and 4.85 s. The timed native loops took 55.1 s and 63.0 s respectively, excluding startup and reset. Maximum measured policy load was 0.0015 s. Peak memory was unmeasured. All runs used the local Mac and incurred no cloud compute charge.

The per-pair record contains initial-state and image hashes, action digests, injected ticks, actual close distances, camera evidence, per-object displacement, placement drift, contact counts, timings and terminal scores. [Paired episodes](paired.json)

## Handoff

DEX-10, core evaluation, owned by the evaluation workstream. Team base `b53b91f`, executable baseline `7dc723c`, participant pack `60b22ac`, MuJoCo 4.0.1, macOS arm64 native engine, three-view JPEGs and local participant SDK HTTP requests. The candidate changes the executable manifest and adds one policy module. It uses the existing Kazy calibration at revision `ab823f483316f619f091c7a2201249b8ef1f5127`. All five calibration snapshot files matched the team's pinned manifest. [Runnable source c0e6445](https://github.com/vikkash27/reality-check-hack/tree/c0e6445480d16ca1310c7e282e6b905e0245e746) · [Calibration snapshot](https://huggingface.co/Kazybek/dexterous-visionik-v1/tree/ab823f483316f619f091c7a2201249b8ef1f5127)

The exact export passed all ten participant self-test checks with the actual calibration both natively and in the offline v13 arm64 image. The v13 arm64 runtime loader self-check also passed. Four focused state-machine tests passed. The repository scaffold passed with the engine Python environment, 249 tests and 28 skipped.

**Retain this tray-recovery challenger for integration.** Generalisation to upright and leaning bolts, nuts, mixed-target recovery, displaced targets outside the initial source, mid-transfer drops, seating failures and physical hardware remains unverified. The fixture trial establishes preservation of an existing sequence. Recovery effectiveness on a fixture and interaction with the separate FLUX guard require their own paired runs. Judged amd64 execution was unverified for this export.

## Reproduce

From the team checkout, provide the specified pack and calibration directories plus an engine Python interpreter with MuJoCo, NumPy, Pillow and OpenCV. On the team Mac, the shared OpenCV installation can be included in `PYTHONPATH`. Set `RUN` to a new output directory.

```sh
mkdir -p "$RUN/baseline"
git archive 7dc723c | tar -x -C "$RUN/baseline"
python3 evaluation/challengers/verified_reacquire/export.py "$RUN/candidate"
export PYTHONPATH=".:rc_sdk:${CV_DIR}"
for arm in baseline candidate; do
  "$ENGINE_PYTHON" -m evaluation.challengers.verified_reacquire.benchmark \
    --engine "$PACK/engine" --source "$RUN/$arm" --weights "$WEIGHTS" --out "$RUN/results/$arm"
done
python3 evaluation/challengers/verified_reacquire/collate.py "$RUN/results" "$RUN/paired.json"
PYTHONPATH="$RUN/candidate:$PYTHONPATH" "$ENGINE_PYTHON" -m unittest \
  evaluation.challengers.verified_reacquire.test_verified_reacquire
RC_WEIGHTS_DIR="$WEIGHTS" RC_SDK_DIR="$PACK/starter/rc_sdk" \
  "$ENGINE_PYTHON" "$RUN/candidate/scripts/selftest.py" --weights "$WEIGHTS"
```
