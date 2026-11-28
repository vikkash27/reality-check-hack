# DEX-16 · M30 bolt pickup and tray placement

**Retain the geometric champion.** It completed 14 of the 16 paired stock resets. The independently selected ACT pickup followed by deterministic transport completed two. Both ACT completions were leaning bolts and both were also completed by the champion.

| Verified on the same resets | Frozen champion | ACT pickup and transport |
|---|---:|---:|
| Rested placement and completion | 14/16 | 2/16 |
| Mean simulator score | 86.496 | 10.257 |
| At least one target pad contact | 16/16 | 7/16 |
| Two pads on the bolt simultaneously | 16/16 | 4/16 |
| Two-pad-supported lift ≥10 mm | 16/16 | 3/16 |
| Two-pad-supported lift ≥55 mm | 16/16 | 2/16 |
| Protective stops | 1 | 6 |
| Maximum cumulative local policy seconds | 0.190 | 8.994 |

ACT issued a close command on 14 starts. Two reached the guarded handoff (steps 700 and 572) and both completed. A third reached a 10 mm bilateral lift and timed out. Three ACT runs hit the force threshold, two crossed the front workspace plane and one crossed the left plane. The champion had one force stop. The limiting stage on this panel was learned pickup. Twelve cases succeeded only with the champion, two with both and two with neither. The paired comparison verified all initial states, all six JPEGs per reset, 32 applied-row digests and zero nonterminal commanded-target reconstruction error. [Paired summary](evidence/selected/summary.json) · [Selected snapshot and case freeze](evidence/selected/act-freeze.json)

## Frozen comparison

The panel commit `b053687` reserves 16 consecutive even seeds, 93618200 through 93618230, cycling through office, workshop, industrial_bay and real_cell. These are unmodified stock public resets with the native M30 bolt, clutter, goal and camera randomisation. Nine bolts lie on their sides, four lean and three stand. The prior repository history had no reference to this seed block. The panel was checked against the 300-parent fit, prior public development panels and the promotion/final seed banks. The bundle builder separately checks the ACT train and validation manifests for any overlap. No sealed cases were opened.

Both arms use the organiser engine at `60b22ac`, 1,200 steps, 20 Hz and `RC_SAFETY_STOP=enforce`. They receive the same quality-90 participant JPEG envelope with the task ID removed and a neutral episode ID, matching the frozen 300 comparison protocol. Each episode has a fresh policy instance, one untimed warmup on a separate episode ID, and a fresh reset. Comparison verifies all six initial JPEG hashes, initial physics state and every applied action's little-endian float64 digest. The final row count includes just the executed portion of a terminal chunk.

The champion is the unchanged `7dc723c` manifest entry with its pinned camera calibration. The challenger uses the independent genuine LeRobot 0.7 ACT export from `2dd26b2`. ACT predicts eight rows from current wrist, left and right RGB plus six measured joints and measured gripper opening. Its public participant emits four and replans. The images, measured state and predicted commands are the participant's only inputs to pickup. The deterministic transport also reads the public goal image and measured palm pose.

The one-way handoff in `e2fa168` requires a sustained close command, a near-table closure, at least 35 mm observed palm rise, measured opening between 0.12 and 0.82, and a measured opening at least 0.10 greater than every requested opening in the previous chunk. This is a proprioceptive proxy for occupancy. The evaluator independently records real two-pad contact and lift. After handoff, the frozen geometry controller rises vertically, transports, lowers and releases using the observed tray. Its starting joint target is HOME plus the exact bounded increments the policy sent. The wrapper reconciles the executor after every response and caches duplicates. It never calls the executor to advance a shadow trajectory. The evaluator audits target agreement at every complete nonterminal chunk.

## Public calibration

On three previously collected public demonstration resets, recorded pickup prefixes handed off at steps 88, 132 and 132 and produced three complete placements with zero target drift. For the genuine step-100 pilot, one empty-gripper handoff occurred because the initially tested guard counted measured opening 0.184 when the prior requested opening reached 0.191. Requiring a measured obstruction removed this false handoff and preserved all three successful recorded controls. The final guard was frozen before the selected checkpoint used the comparison panel.

The guarded pilot recorded zero pad contacts and three stops on those public controls. Its pad midpoint diverged more than 20 mm from the recorded control's bolt-relative position by steps 7, 3 and 3. At the recorded control's first close, its lateral distances to the bolt body origin were 176, 370 and 336 mm, compared with 7, 14 and 18 mm for the recorded pickup. Only one pilot episode issued a close command, at 363 mm lateral separation. These are evaluator-only spatial measurements. The complete per-case values, including height, closure, force and workspace-plane stop, are in [the public diagnostic](evidence/pilot/obstruction/diagnosis.json).

## Reproduction

From the repository root in the shared local evaluation environment:

```sh
source /Users/vikkash/.t3/projects/reality-check-hack/.local/scale-public/v1/env.sh
module=evaluation.challengers.act_bolt
out=$(mktemp -d)
"$SCALE_PY" -m "$module.run" champion "$out/champion" --workers 3
"$SCALE_PY" -m "$module.run" recorded "$out/recorded" --public-smoke
modal volume get -e main reality-check-flux3-pilot runs/act-bolt/standalone01a/step-10000 "$out"
"$SCALE_PY" -m "$module.bundle" "$out/bundle" "$out/step-10000" "$RC_WEIGHTS_DIR" \
  2dd26b239ee9e7d9c9651623a97a83ad77bc3b05 e2fa168b232ea8c2d6fd2c94547f96cfd9a9cc3d \
  520a842a76111cd40dc9ce1745bc9d41564c8865caf3153bcf307ca6ffc16443

# Local Apple Silicon inference environment used for the physical evaluation
uv venv "$out/act-env" --python 3.12
uv pip install --python "$out/act-env/bin/python" 'lerobot==0.7.0' 'torch==2.15.0' \
  'torchvision==0.29.2' 'opencv-python-headless==4.13.0.92' 'numpy==2.2.6' 'pillow==13.0.0'
export ACT_PYTHON="$out/act-env/bin/python" RC_SDK_DIR="$PWD/rc_sdk" HF_HUB_OFFLINE=1
export ACT_SOURCE="$out/bundle/source" ACT_SNAPSHOT="$out/bundle/weights"
"$SCALE_PY" -m "$module.run" act "$out/act" --workers 3
"$SCALE_PY" -m "$module.compare" "$out/champion" "$out/act"
evaluation/challengers/act_bolt/image_check.sh "$out/bundle" "$RC_ENGINE_DIR/.."
PYTHONPATH="$ACT_SOURCE:$RC_SDK_DIR:$PC_TEACHER:$PWD" "$ACT_PYTHON" -P -m unittest "$module.test_act_bolt" -v
make check PYTHON="$SCALE_PY"
```

Native physics used macOS ARM64, MuJoCo 4.0.1, OpenCV 4.13.0 and an Apple M4 Pro. The exact deployable ACT participant ran in a local inference subprocess. Cumulative call time includes the local JSON pipe for ACT and an in-process call for the champion. Neither measurement includes network HTTP, engine time or GPU inference. The independent runtime check uses the organiser's published Linux ARM64 v13 image, offline and read-only, with `rc_runtime --selfcheck` and the unchanged actual-snapshot self-test.

## Trace format

Each report has a corresponding JSON trace. The local runner compresses its output and the evidence publisher verifies and expands it before committing. `calls` contains request step, phase, row count and wall seconds. `rows` contains post-step index, seven applied command values, number of contacting target pads, change in bolt height from reset in metres, goal predicate, at-rest predicate and release predicate. Extended traces also include the vector from the bolt body origin to pad midpoint in world metres, measured gripper and palm position. The first open-gripper movement is reported as approach, the first gripper command below 0.5 as close, and rest placement requires every goal, rest and release predicate. The organiser's consecutive-success hold determines final completion.

Optional recording uses `ACT_CAPTURE_DIR` and `ACT_CAPTURE_SEED` to save actual decision JPEGs during a run. Pass that directory, an output RRD path and the corresponding extended report paths to `python -m evaluation.challengers.act_bolt.recording` in an environment with `rerun-sdk==0.26.2`. Each arm has camera views, goals, gripper and action traces and terminal events. Capture, reporting and Rerun never execute inside the participant.


## Handoff

DEX-16 evaluation, core lane, Vikkash Sureshkumar integration owner. Input integration commit `f9b931e`, panel preregistration `b053687`, participant freeze `e2fa168`, first complete paired results `c713d2b`. Owned scope is this directory. The 101 training and four validation parents belong to the learning workstream. The step-10000 result was selected there before evaluation. Immutable weights are in private Modal volume `reality-check-flux3-pilot` at `runs/act-bolt/standalone01a/step-10000`. The selected model SHA-256 is `520a842a76111cd40dc9ce1745bc9d41564c8865caf3153bcf307ca6ffc16443`.

The eight scoped tests pass in the learner environment. The repository check passes 283 tests with 16 skips. Native ARM64 organiser v13 selfcheck resolved the candidate with the real loader and actual weights, followed by 16 self-test passes and zero skips. [Scoped tests](evidence/selected/scoped-tests.txt) · [ARM64 actual-snapshot result](evidence/selected/organiser-arm64.txt)

The paired native runs used local compute. No demonstration generation, submission, calibration refit or change to production entry points was performed. No runtime dependencies were added to the repository. ROS or real-arm behavior and hidden-task generalization were outside this test. A separate hybrid checkpoint requires an independent freeze before comparison.

The selected export also passed the native AMD64 v13 organiser self-test on an RTX PRO 6000 Blackwell Server Edition (16 passes, zero skips). The service took 17.83 s to reach ready. After three warmups, 30 full loopback HTTP calls cycled three earlier public reset packets, each with a fresh episode ID. Median was 19.09 ms, p95 was 23.15 ms, and GPU memory after warmup was 863 MiB. These are reset-request timings. The matched closed-loop measurements above come from the native Mac engine. Modal metered 64.0 GPU seconds, 256.0 CPU-core seconds and 768.0 GiB-seconds of memory for the deployment probe, estimated at $0.0691 using the account's listed rates. [AMD64 actual-snapshot self-test and HTTP timings](evidence/selected/amd64/organiser.txt) · [Metered usage](evidence/selected/amd64/usage.json)
