# Public-observation task-space constraint challenger

One controller completed 12 of 12 native TransferWorld relocations. Open-gripper no-op completed 0 of 12 at the same 360-step horizon. Nine pairs were development iterations. After freezing the controller, the fourth seed in each row succeeded on its first run.

| Scene | Paired seeds | Controller | No-op | Maximum lift with pad contact, range across trials | Final moving-part horizontal error |
|---|---|---:|---:|---:|---:|
| Development bin | 60000–60003 | 4/4 | 0/4 | 118–123 mm | 3.6–20.2 mm |
| Development raised platform | 60100–60103 | 4/4 | 0/4 | 150–159 mm | 2.6–15.3 mm |
| Independent loose-block training stack | 851201–851204 | 4/4 | 0/4 | 178–185 mm | 3.8–12.9 mm |

Every pair started from identical current and goal images in all three views. The external evaluator checked contact with the correct support, horizontal tolerance, less than 6 mm vertical error, release from the robot, angular speed below 0.65 rad/s, linear speed below 0.035 m/s and six consecutive qualifying control steps. Bin and platform horizontal tolerance was 24 mm. The stack required both bodies upright within 0.15 rad, the upper block within 15 mm of its target on the loose lower block, and the lower block within 10 mm of its target on the pad. No-op retained the lower block's initial placement on all four stack seeds. Controller completions took 227–240 steps. Per-seed positions, contact lifts, timings, phase transitions, support errors and source hashes are in [native-pairs.json](evidence/native-pairs.json).

## Controller

The first named colour selects the moving part. At reset, changed pixels in current and goal RGB isolate that part in each image. Rays from the wrist and tripod cameras estimate the initial and desired locations of its visible upper surface. The difference in height specifies how far to raise the placement surface. The wrist image refines the grasp during approach. A single sequence of geometric constraints maintains clearance, grasps, lifts, transports, aligns and releases the part. The measured palm position gates each motion. The pre-release alignment estimates the held part's lateral error from both side views and adjusts the palm target. Differential IK uses the repository's public arm geometry and emits four commanded increments per observation, each bounded to 0.018 rad.

The controller receives only RGB, instruction and measured proprioception through `TransferWorld.observe()`. It runs locally with NumPy and OpenCV. Scene construction, ground-truth body positions, contacts and scoring are confined to the evaluator. Seed, scene family and success predicates are unavailable to the controller.

The training stack generator builds two loose blocks and one fixed pad from its own seed and specification. It uses the native TransferWorld robot, physics, observations and scoring by supplying the new layout at construction. Its seeds, layouts and parent IDs are independent of the reserved validation and final scenes.

## Reproduce

Use a Python environment with the participant engine dependencies and OpenCV. Commands below refer to the verified local installations. Run from the repository root containing this challenger and TransferWorld.

```sh
export RC_ENGINE_DIR=/Users/vikkash/.t3/projects/reality-check-hack/.local/contestant-pack/engine
export PYTHONPATH=/private/tmp/rc-vision-8c97/venv/lib/python3.11/site-packages
sim_python="$HOME/Downloads/reality-check-practice/engine/.venv/bin/python"
"$sim_python" -m unittest discover -s tests -p test_constraint_controller.py -v
"$sim_python" -m evaluation.challengers.constraints.benchmark --output /tmp/constraint-native-pairs.json
```

## Handoff

EVAL-CONSTRAINTS belongs to the evaluation owner. Input main revision was `ece3f4a07df1815773b771d6f3c28a38e19fa848`, TransferWorld was `15104cb0ec82910c26eb61e9952ca5dcf8f18998` and the frozen implementation was `a9681b8b0a3988e6e36a634d0bd1af28f0e0d8ae`. The participant pack was `f864e36a1fd1d948222db176a43043a7e3b8db03`. The 24 rollouts took 13.1 seconds on Apple Silicon with MuJoCo 4.0.1 and OpenCV 4.13. Four challenger tests and seven native TransferWorld tests passed. The scaffold check ran 170 tests with 25 optional skips. Dependencies for the shared submission are unchanged.

Scope is single-part relocation with a visible colour cue and matching initial/goal wrist camera poses. The independent stack uses a larger lower block and initially clear access. The controller has no learned grounding, grasp reacquisition, insertion control or multi-object sequencing. All measurements use native RGB arrays. HTTP/JPEG latency, judging runtime, reserved families, real hardware and the official public tasks were untested. Retain this as a comparison controller for clear colour-specified relocation on further development cases.
