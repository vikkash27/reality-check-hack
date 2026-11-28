# DEX-16 contrasted stock-kit goals

The final challenger completed **6/12** blind episodes versus **5/12** for the champion. It gained one M36 tray placement and preserved all five champion successes. Both siblings completed on 2/6 parents versus 1/6. Keep the shipping champion. This is a candidate for a larger independent destination-switch test. The six authored parents provide no estimate of undisclosed task performance. [Matched terminal records](evidence/paired.json)

| Blind contrast | Champion episodes | Challenger episodes | Parents with a verified physical switch, champion → challenger |
|---|---:|---:|---:|
| M30 versus M36 to the tray | 2/4 | 2/4 | 0/2 → 0/2 |
| M36 to the tray versus pocket | 1/4 | 2/4 | 0/2 → 1/2 |
| Nut then bolt versus bolt then nut | 2/4 | 2/4 | 1/2 → 1/2 |

On parent **98174023**, both siblings contacted the M36 nut at step 110. The challenger moved it 382 mm for the tray and 293 mm for the pocket, released it, and met the pack's six-tick hold at steps 249 and 232 respectively. Neither decoy moved at the recorded 0.001 mm precision. The champion placed the nut in the pocket and held for all 1,200 steps when asked for the tray.

On the two source-switch parents both arms placed the M30 and missed the M36. The challenger held for unresolved source evidence on 98174020 and unconfirmed tray occupancy on 98174021. Both arms completed both orders on 98174024. On 98174025 both contacted the correct first part in each sibling but failed to finish either order. The bolt-first sibling violated the ordered scorer in both arms.

There were zero nongoal contacts, zero nongoal displacements above 10 mm, zero decoy-seat violations and zero protective stops across the 24 final episodes. The largest measured nongoal displacement was 7.162 mm. Mean authored score rose from 37.20 to 45.34. Peak cumulative native policy-call time per episode was 1.1324 s for the champion and 0.8667 s for the challenger. Eight of the 12 paired applied action streams were byte-identical.

## Physical evaluation

The frozen champion is the integrated grey-kit participant at `7dc723c`. Both arms load the same five files from `Kazybek/dexterous-visionik-v1@ab823f4`. The final comparison runs on the participant portal pack `60b22ac` and uses its stock tabletop simulator, meshes, camera renderer and scorer. Each parent has two complete episodes per arm. The evaluator verifies that every sibling and both arms start with identical physics, current RGB and proprioception. For a given request the two arms also receive identical goal JPEGs. A new participant instance sees the same opaque episode identifier on every trial.

- **Source contrast.** Two layouts each contain an M30 nut, an M36 nut and a washer. Both requests use the tray, but change which nut belongs there. A physical switch requires the correct first contact and more than 10 mm of movement of the requested nut for both siblings, different applied commands, and no nongoal part moving more than 10 mm.
- **Destination contrast.** Two further layouts request the same M36 nut in the tray or its matching hex pocket. Both destinations must score a released, at-rest placement to verify the switch. The other nut, washer and other fixture seats are distractors.
- **Order contrast.** Two layouts contain an M30 nut, an M16 bolt and an M24 decoy bolt. The sibling swaps the requested pocket/bore placement order. The goal photographs represent the same final arrangement. Both siblings must complete in the scored order and make their first contact with the first requested part. Merely issuing a different first command earns no switch.

The six parents vary room, start pose, part separation and fixture clearance. Source and destination layouts alternate an M33 and an M16 washer at different spawn regions. The four rooms use the pack's public variation profile. The case list, both source digests, engine digest and weight digest were published before the final seeds ran. [Frozen manifest](freeze.json)

## Participant change

The challenger adds one single-placement route for size-selected nuts going to the tray. It identifies the requested nut by its fixed-camera silhouette and its disappearance in the goal. It projects the tray centre into the goal wrist photograph using the camera pose that best fits the cyan fixture outline. Grey material at the centre and surrounding cyan confirm occupancy. Missing source evidence, an ambiguous camera pose or an unconfirmed destination produce a hold. The existing nut executor performs pickup and release. Its grasp, insertion and wrist motion code is shared by both arms.

The calibration regression uses previously released development seed 918161. On a single reset, an M36 tray goal and matching instruction produce a tray placement plan. Changing only the text to request the M30 nut or a pocket produces a hold. With the M36 pocket goal, a pocket instruction selects the pocket and a tray instruction holds. These checks run against the exported participant entry point.

## Runtime and reproduction

Each CPU sandbox executes an independent participant and simulator until the scorer confirms six consecutive ticks, a protective stop fires, or the 1,200-step limit is reached. The worker strips task IDs, seeds and simulator diagnostics from policy inputs, enables force-stop enforcement, and rejects an exhausted 60-second cumulative native act budget. The evaluator samples first contact, displacement of every part, goal order, scorer violations and applied joint targets on every physics step. The JSON records native call times. HTTP latency, deployment startup and peak RSS require separate measurements.

From the team checkout, set `PACK` to the extracted portal pack, `WEIGHTS` to the pinned five-file snapshot, `RUN` to a working directory and `MODAL_PYTHON` to the authenticated Modal interpreter. Use Python with the pack engine dependencies, OpenCV 4.13 and its SDK for local tests. The cloud launcher needs the team's authenticated Modal Python and the uv CLI. All output paths must be new.

```sh
set -eu
D=evaluation/challengers/goal_contrast_v2
export RC_ENGINE_DIR="$PACK/engine" RC_WEIGHTS_DIR="$WEIGHTS"
python "$D/export.py" "$RUN/arms"
PYTHONPATH="$RUN/arms/challenger:$D:.:$PACK/engine:$PACK/starter/rc_sdk" \
  python -m unittest test_panel evaluation.challengers.kit_grounding.test_choice
PYTHONUNBUFFERED=1 RC_SDK_DIR="$PACK/starter/rc_sdk" \
  python "$RUN/arms/challenger/scripts/selftest.py" --weights "$WEIGHTS"
"$MODAL_PYTHON" "$D/launch.py" "$PACK" "$WEIGHTS" "$RUN/results"
python "$D/compare.py" "$RUN/results" "$RUN/paired.json"
"$MODAL_PYTHON" "$D/meter.py" "$RUN/usage.json" "$RUN/results"
```

The local regression checks also ran the unmodified public bolt-to-tray and combined fixture tasks on the final champion and challenger. Both arms completed both tasks with byte-identical applied joint and gripper streams. [Public control records](evidence/public-controls.json)

For the two public controls and three known development goals, run the local harness in separate processes for each participant. The known parent rendered in the real-cell room has one fixed starting state for all three goals. The final challenger placed the M30 nut in the tray in 257 steps, the M36 nut in the tray in 241 and the M36 nut in its pocket in 232. The champion completed the first and third. Only the requested nut was contacted in each challenger trial. This parent informed development and is excluded from blind results. [Development control](evidence/development-control.json)

```sh
for arm in champion challenger; do
  PYTHONPATH="$PACK/engine:$PACK/starter/rc_sdk" RC_SAFETY_STOP=enforce \
    python "$D/controls.py" "$arm" "$RUN/arms/$arm" "$RUN/$arm-controls.json"
done
```

## Earlier runs

The first launch at `a0228bd` used the earlier public mirror `d2d6c87`. Its application was stopped after the pack mismatch was identified, and none of its scores enter the comparison. The corrected launcher checks the input pack against the repository portal manifest as well as the frozen engine hash.

The initial portal run at `39b4f74` used six untouched parents and the original wrist projection. It recorded 5/12 terminal completions against 7/12 for the champion. The original projection rejected tray occupancy on all six tray requests. The camera fix used released development parent 918161 and the public fixture silhouettes. The final comparison uses a separate six-parent block. Both portal runs retain their full evidence. [Original portal comparison](evidence/before-registration.json)

## Handoff

DEX-16, core evaluation lane, Vikkash integration owner, Codex implementation. Input team checkout `75ad4f5`. The owned files are confined to this directory. Final executable and panel freeze `8553fbefbddf266d83c5eef9c60892eaa9bd709c`. Rebuild either whole participant from the frozen grey-kit Git tree with the export command above. The challenger adds one participant module and one routing hook. The champion remains available by selecting the unmodified export.

The final run used six concurrent CPU sandboxes at most, each requesting two cores and 4 GiB. Modal recorded 2,195.49 core-seconds, 4,390.98 GiB-seconds and zero GPU-seconds across 24 finished sandboxes. At the provider's recorded rates, the final run cost an estimated $0.1158. Across the stopped mirror launch, the earlier portal run and the final run, estimated compute was $0.2629. Both portal apps completed and the mirror app stopped. No resource-exhaustion or HTTP 429 was observed. [Provider counters, sandbox IDs and rate source](evidence/usage.json)

Seven focused checks passed. The exported challenger passed the organiser's ten self-test checks with the real calibration snapshot and reported `ALL PASS`. The ten known-development and public control episodes reproduced their reset hashes, physical actions, outcomes and contact/displacement evidence. The local scaffold passed 291 tests including 16 skips. This work used authored evaluation and released development examples only. No new model, training data, sealed evaluation, dependency, promotion or official submission was made.
