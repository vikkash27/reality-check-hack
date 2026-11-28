# DEX-10 grasp outcome verifier

The CPU student finished **18 of 24** native MuJoCo episodes, including two covered-camera bolt placements that the handcrafted controller missed. The base executor finished 14 and the handcrafted controller finished 16. All three completed the 12 episodes with normal gripper actuation, including the six with the right camera covered. The student requested 12 retries. Six reached a second close, acquired the part and completed placement. The six student failures followed correct retry requests. On one bolt layout and two washer layouts, the wrist refinement failed to find the part again before a second close, under both camera conditions.

| Frozen controller | Placements | False retry / 12 occupied | Missed retry / 12 empty | Step limits | Mean engine score |
|---|---:|---:|---:|---:|---:|
| Base executor, 7dc723c | 14/24 | 0 | 6 | 10 | 56.50 |
| Handcrafted retry, c0e6445 | 16/24 | 0 | 3 | 8 | 64.23 |
| Paired RGB/proprio student | 18/24 | 0 | 0 | 6 | 71.97 |
| Frozen opening-only classifier, post-hoc terminal replay | 18/24 | 0 | 0 | 6 | 71.97 |

After the original comparison, commit `6205106` fixed a further terminal replay of the already-trained opening-only control. In all 24 episodes that control produced exactly the same full issued and applied command journal, stage sequence, step count, terminal reason and score as the paired student. The additional RGB features delivered no observable benefit on this panel.

Every controller reached the verification point in all 24 cases. Initial simulator state, initial wire packet, pre/post participant packets, verification state and the entire applied command prefix matched across arms in each case. All three had zero protective stops, wrong-part contacts, wrong-part moves over 10 mm or task violations. The pack's force, momentum and power checks ran in measure mode. Peak cumulative direct policy call time for the student was 0.66 s, with a maximum 0.082 s load time. HTTP transport and peak memory were unmeasured in these rollouts. These 24 cases share six parent layouts and deliberately overrepresent failed grasps.

## What the student learned

The executor selects the part and its initial grasp using the instruction, current RGB and goal views. It records a participant observation before closure, acts, then observes again at completed lift. The offline teacher labels the requested part acquired when it is touching the robot and its body origin is at least 30 mm above reset. The engine contact set includes pads, arm and wrist. This is a simulated acquisition proxy. Its output and the intervention flag never enter the student. The second observation before acting again follows the pattern described in [Apple's AMP method](https://apple-aiml-research.github.io/ml-amp/).

An L2 logistic regression uses measured gripper and palm changes, source appearance relative to the goal in the calibrated right camera, wrist appearance and left-view change. It returns the probability of acquisition. An empty prediction permits one native reacquisition attempt at the source. A further retry request enters hold. All issued commands come from the existing tray action primitives. No FLUX features or checkpoint were used. The existing FLUX fastener specialist used parents 10004, 10006, 10038, 861214 and 861222. We found no cached FLUX activations aligned to the new wire pairs.

The fixed decision threshold was 0.5. The 40 first training attempts comprised 20 occupied and 20 empty grasps. The 24 first validation attempts comprised 12 occupied and 12 empty. Both the paired model and a separately fitted gripper-opening-only model classified every first attempt correctly in training, validation and the physical test. All clean conditions yielded an occupied first grasp and all forced-open conditions yielded an empty one. This panel leaves visually useful cases such as a wrong part in the jaws, a slip or an empty grasp with an occupied-looking opening unresolved.

## Data and training handoff

Pre-registration commit `a2f607f` fixes the exact 10/6/6 train/validation/test parents, room schedule, visible/covered views and clean/forced-open actuator delivery. The test parents stayed untouched until the trained parameters and runtime were frozen at `ae6ebf5`. [Protocol](PROTOCOL.md) · [seed allowlist](protocol.json) · [frozen hashes](evidence/freeze.json)

There are 52 train and 31 validation grasp pairs including later attempts. All six current/goal view roles across the two observations, instruction, measured proprioception and step stamps are in compressed local participant packets. The hash of each full packet pair is its filename. The manifest joins it to the teacher's contact/elevation label and to the verified command prefix. The classifier fit consumes only the first attempt per episode. Each layout's four conditions remain together. [Pair manifest](evidence/pairs.json) · [per-example classifier predictions](evidence/controls.json)

Successful episodes from nine training parents and five validation parents supplied the action export. It contains 38 training windows (28 transfer, 10 retry) and 20 validation windows (15 transfer, 5 retry). Admission requires a successful terminal episode, a physically correct teacher decision, no wrong contacts or moves and 16 subsequent contiguous, intervention-free controls. Each window contains one six-view RGB observation at the verification step, seven measured state values and 16 seven-channel actions. The first six action values are changes to the engine's commanded target. The seventh is the absolute gripper command. The data are native simulated trajectories. The training loss for these windows has not been measured. [Window manifest and checksums](evidence/manifest.json)

On the team Mac the measured artifacts live under this worktree's ignored `.local/grasp-outcome/v1/`. `frozen/model.json` contains both fitted classifiers. `train/handcrafted/` and `validation/handcrafted/` hold wire pairs and command journals. Pass `flux-windows/` as the first source to `training.transfer_fit_data.read`, which checks every window checksum and split. `training.transfer_fit.observation` constructs the six-view observation used by the FLUX trainer. The first source receives the loader's existing `legacy` tag. Preserve this pilot's manifest attribution when combining datasets.

## Reproduce

Run from the repository root using a new ignored run directory. The source export at c0e6445 adds only its verification module and manifest to 7dc723c. The base arm invokes the unchanged TransferDispatchPolicy. Provide the existing participant pack at revision 60b22ac, the pinned Kazy vision-IK calibration snapshot ab823f4 and a Python 3.12 native environment with the engine dependencies, CPU Torch and safetensors.

```sh
export RUN="$PWD/.local/grasp-outcome/reproduction"
mkdir -p "$RUN/source"
git archive c0e6445 | tar -xf - -C "$RUN/source"
export PYTHONPATH="$RUN/source:$PWD:$PWD/rc_sdk"
export RC_ENGINE_DIR="$PACK/engine"
export RC_WEIGHTS_DIR="$CALIBRATION"
python -m unittest training.grasp_outcome.test_pilot
python -m training.grasp_outcome.rollout train handcrafted "$RUN"
python -m training.grasp_outcome.rollout validation handcrafted "$RUN"
python -m training.grasp_outcome.dataset "$RUN" "$RUN/flux-windows"
python -m training.grasp_outcome.fit "$RUN" "$RUN/frozen"
for arm in executor handcrafted student; do
  python -m training.grasp_outcome.rollout test "$arm" "$RUN" --model "$RUN/frozen/model.json"
done
python -m training.grasp_outcome.opening_control "$RUN"
python -m training.grasp_outcome.report "$RUN" "$RUN/report" --opening-replay
python -m training.grasp_outcome.selftest "$RUN/contract" "$RUN/frozen/model.json" "$CALIBRATION" "$PACK"
make check PYTHON=python
```

## Core handoff

DEX-10, learning and evaluation owners, Codex, CORE, DONE. Input team revision a2b12e5. Owned path `training/grasp_outcome/`. The 64 data-collection episodes and 96 physical-test episodes consumed 587 summed native rollout seconds, including concurrent arms and the opening-only replay. Cloud compute spend was zero. No dependency changes. This work used the local arm64 Mac, MuJoCo 4.0.1, pack 60b22ac and existing calibration. The native participant self-test returned **ALL PASS** with the real local calibration and frozen CPU verifier, ten checks. Five focused pilot tests and four inherited handcrafted retry tests passed. Rebuilding the fitted parameters and 58 windows from the staged captures reproduced the frozen model, predictions and manifest hashes. The repository scaffold ran 273 tests, eight skipped. Judged-image runtime, real hardware, FLUX fitting and official competition performance remain untested. [Participant self-test](evidence/selftest.txt) · [per-episode evidence](evidence/physical.jsonl) · [aggregate results](evidence/summary.json)

Keep the export as a recovery-training dataset. The next experiment should separate actual acquisition from measured opening on new parents, and measure wrist re-localisation after a correctly detected miss. The current evidence supports a bounded retry on this tray regime. It does not establish a FLUX improvement or a reason to promote the paired RGB head over the opening-only control.
