# Bolt grasp and lift in public MuJoCo practice

One confirmed bolt lift across three capped `bolt_to_tray` episodes. The engine awarded **0/3 completions and 0.00 points**. This practice-only controller ends at lift and hold. FLUX remains primary.

| Seed | Instruction variant | Result at step 180 | Cumulative /act |
|---|---|---|---:|
| 0, development | Bolt | The fingers retained the bolt as the palm rose from −0.071 m at step 90 to +0.103 m at step 180. Final measured opening was 0.25. | 0.124 s |
| 1, held out | Washer | The instruction gate kept the gripper open at home. | 0.021 s |
| 2, held out | Bolt | The gripper approached the bolt off-centre and stayed open. The palm stalled at −0.041 m, about 36 mm above the close waypoint. | 0.165 s |

[Right and wrist camera evidence at steps 0, 90 and 180](observations.jpg) · [Native runner output](practice-report.json)

The evidence sheet uses replayed policy-camera JPEGs. Each source JPEG matched the corresponding SHA-256 in the measured runner journal before resizing. Palm heights are measured in the robot base frame. Seed 0 was used to select the closing height after an initial descent stalled. Neither held-out case demonstrated a grasp. The 180-step cap covers nine simulated seconds. The test establishes a grasp primitive on the development example only.

## Controller

For a bolt-to-tray instruction, the policy differences the current and goal right-camera RGB frames near the visible cyan fixture to find a coarse bolt location. It uses the published nominal right-camera pose to intersect a ray with a plane near the table. During approach it repeatedly projects grey, elongated components from wrist RGB through the calibrated wrist camera using the measured palm pose. The shaft direction sets the finger heading. A damped IK solver integrates the commanded joint target in six-step chunks. Measured palm position gates descent, closure and lift. Once raised, the policy holds the gripper closed. The controller uses NumPy and OpenCV and runs without model weights.

On seed 2 the wrist view still shows the bolt alongside one finger when descent stalls. The policy freezes its visual estimate on descent, assumes one surface height, and waits indefinitely for the close waypoint if contact prevents reaching it. A follow-up could use recent wrist frames to recenter or retreat on a stalled approach. Placement, release, washer manipulation and broader evaluation are open. Keep this experiment separate from the submission candidate.

## Reproduce

Task `eval/vision-ik`, evaluation owner, core lane. Base `ef1b35f63f1e6edb97c57f6143bc12c9936ec51e`. Measured policy `022c5ea0b46923c8a10844e39e55e1acb7a806c8`. Only the challenger directory is exported. The published pack revision is `f864e36a1fd1d948222db176a43043a7e3b8db03`. The run used native Apple M4 Pro arm64, MuJoCo 4.0.1 with CGL, Python 3.11, NumPy 2.4.6 and OpenCV 4.13.0.92. This was a local run, with zero cloud spend. The measured runner command took 23.73 s wall time. Readiness wait was 0.00 s against the already-running server and three warmup calls took 0.21 s. Peak memory and cold startup were unmeasured. Judged-image execution and an end-to-end champion comparison remain untested.

From the repository root, prepare a temporary export and a local policy environment. The public pack's native engine and runner environments must already be installed. Use available private loopback ports.

```sh
pack="$HOME/Downloads/reality-check-practice"
run_dir=$(mktemp -d)
mkdir -p "$run_dir/policy" "$run_dir/empty-weights"
git archive 022c5ea0b46923c8a10844e39e55e1acb7a806c8:evaluation/challengers/vision_ik | tar -x -C "$run_dir/policy"
uv venv "$run_dir/venv" --python 3.11
py="$run_dir/venv/bin/python"
uv pip install --python "$py" ./rc_sdk 'numpy==2.4.6' 'opencv-python-headless==4.13.0.92'
(cd "$run_dir/policy" && "$py" -m unittest -v test_challenger)
cp -R scripts "$run_dir/policy/"
(cd "$run_dir/policy" && "$py" scripts/selftest.py --weights "$run_dir/empty-weights")
(cd "$pack/engine" && MUJOCO_GL=cgl exec .venv/bin/python -m rc_engine --tasks bolt_to_tray --host 127.0.0.1 --port 18473) &
engine_pid=$!
(cd "$run_dir/policy" && exec "$py" -m rc_sdk --port 18474) &
policy_pid=$!
trap 'kill "$engine_pid" "$policy_pid" 2>/dev/null || true' EXIT
(cd "$pack/runner" && .venv/bin/python -m rc_runner.practice \
  --engine http://127.0.0.1:18473 --policy http://127.0.0.1:18474 \
  --tasks bolt_to_tray --seeds 0-2 --judged --scenario-seconds 60 \
  --max-steps 180 --journal-dir "$run_dir/journals") > "$run_dir/report.json"
```

Four challenger tests passed. The organiser self-test loaded the exported class and returned `ALL PASS` with ten passes. The official native runner recorded 66 delivered calls, zero held steps, zero clamps and zero safety notices. The configured cumulative request cap was 60 s. The native report prints the pack's standard 90 s budget.
