---
language: en
license: apache-2.0
tags:
- robotics
- reality-check
- behavior-cloning
- joint-control
---

# Reality Check learned joint trajectory experiment

A small standalone learned motor policy trained on successful simulated UR12e fastener trajectories. This is an experimental checkpoint with measured transfer failures and force-limit crossings. The frozen geometric release remains the current recommendation.

The model predicts a complete six-joint reference trajectory and absolute gripper schedule conditional on an initial observation. A generic tracker emits four-step chunks of commanded joint-target increments bounded to 0.018 rad per 50 ms step. The model controls the robot independently of the adaptive dispatcher. It supports bolt-to-tray, washer-to-tray, nut-to-tray and nut-to-pocket contexts. It abstains on untrained ordered compositions.

## Trained tensors and data

Four ridge-fitted conditional trajectory heads use 64 knots with six commanded-joint targets and one absolute gripper opening per knot. Each has 233 input features and 448 output values. The coefficient matrices have rank bounded by the number of independent successful training parents minus one. All coefficients and gripper schedules were fitted from actual successful trajectories. There are no external pretrained weights.

Training admitted 20 successful layouts from a 32-layout panel, comprising seven bolt-to-tray, four washer-to-tray, four nut-to-tray and five nut-to-pocket episodes. Their 5,294 action rows are actual applied differences in the commanded joint target plus absolute gripper opening, and the trace writer verified them against adjacent command states. Failures supplied no imitation labels. Successful bolt retries and nut push/reacquisition trajectories are included in the recorded demonstrations.

Public current and goal wrist, left and right JPEGs, instruction context and initial proprioception form the feature input. RGB geometric registration provides initial source and destination estimates. Six coarse RGB reductions carry scene context. The generic tracker uses current measured joints on every call. The fitted model does not update visual scene features during the episode.

## Evaluation design

Train and development use office/workshop layouts. Final uses sixteen independent real_cell/industrial_bay layouts with source yaw outside the training range and M24 nut-to-pocket after M30 training. A separate four-layout block requests an unseen ordered M16-bore insertion followed by washer-to-tray. Four untouched public task controls measure regressions. Each method is reset on identical physical states. Initiation, pickup and correctly released settled placement are reported separately.

The frozen matched results reject promotion. On the sixteen final canonical requests, the standalone learner initiated 16, picked up 3 and completed 2 placements. The adaptive comparison initiated 15, picked up 10 and placed 8. The learner hit eight simulated TCP force stops, while the comparison hit zero. The two learned completions, seeds 7793102 and 7793106, were both new nut-to-tray successes against the canonical comparison, and eight canonical comparison completions were lost.

On the same sixteen final starts with unfamiliar composed paraphrases, the adaptive dispatcher initiated zero tasks. The standalone policy initiated sixteen and completed the same two placements, with byte-identical learned actions to its canonical runs. This establishes initiation beyond the old dispatcher on this small authored panel. The separate unseen ordered M16-insertion then washer-placement block yielded zero initiations and zero completed assemblies for both policies. Four public regression controls finished zero with the learner and three with the adaptive comparison. Two learned public trials hit force stops.

Development finished 2/8 with the learner against 6/8 adaptive. Removing only the coarse RGB pooling features also finished 2/8. The ablation retains the initial RGB geometric localisation, so it does not remove all visual information. The initial model captures four short motion families and fails broad transfer. Its 2/16 success and force-stop rate are inadequate for release or real-arm use.

The exact learned snapshot passed the organiser self-test, 10/10 ALL PASS, inside the network-blocked pinned rc-policy-v13 CPU image. A full local HTTP episode for final success 7793102 made 82 calls, used 0.171 seconds cumulative HTTP act time, and reproduced the native applied-action hash and score. Startup took 0.015 seconds. This local HTTP measurement is distinct from a full judged GPU rollout. All 20 admitted teacher episodes independently reproduced every command, measured state, action array and physics hash over 5,294 steps.

## Offline use

The snapshot includes the four NPZ heads, checksummed model_config.json, training provenance, a runtime/ source folder, attribution and this licence. Given one complete organiser schema-v3 step-zero observation JSON, run:

```sh
OPENBLAS_NUM_THREADS=1 python run_inference.py observation.json
```

For persistent serving, use the source export's learned_motion.participant:LearnedMotorPolicy entry point. All model files load locally from /weights. The public camera dimensions and ordering are assumed. Unknown contexts or missing visual registration cause an abstention action.

The checkpoint is tied to the simulation cell and camera calibration. Real-arm behaviour, unknown geometry and general multi-step assembly have not been established.
