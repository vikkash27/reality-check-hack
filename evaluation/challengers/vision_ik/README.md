# Camera-based bolt pickup and tray placement

This native-practice challenger now completes the full sequence: detect, approach,
grasp, lift, align over the tray, lower, release and retract. It uses only the
contestant images, instruction and proprioception. No simulator object poses enter
the policy.

Latest final-controller native runner results:

| Seed | Part | Completion | Steps / simulated time | Points |
|---|---|---|---|---:|
| 0 | Bolt | Success, 100% precision | 222 / 11.10 s | 99.34 |
| 2 | Bolt | Success, 100% precision | 241 / 12.05 s | 98.16 |

**2/2 bolt cases completed; mean 98.75 points on those two cases only.**
Neither run had clamped/held actions or safety notices. Total `/act` time was
about 0.2 seconds per episode. [Exact results and source hashes](placement-report.json).

The input controller scored 0 on seed 0 over the full 1,200-step horizon. An
intermediate placement candidate scored 99.47 on seed 0 but failed seed 2; its
four-seed screen scored 24.87 overall because both washer variants also held.
The final correction was retested on the two affected bolt cases. Washer handling
is unchanged and remains unsupported; no four-seed final mean is claimed.

The subsequent four-seed screen exposed a closing-state deadlock on seed 2. The
final controller makes closing and opening timed holds after reaching their
waypoints, so contact-induced palm displacement does not prevent lift or retreat.
Its retry uses the existing object prior and live wrist images; it does not mistake
the moved arm for a new object in a fresh side-image difference.

## Scope and limitations

- Bolt-to-tray only. Washer instructions (odd seeds) and fixture insertion are
  still explicit open-gripper holds; four hidden tasks are untested.
- The destination detector reads the cyan fixture edge from the goal wrist image.
  Projection uses the public simulator's fixed goal capture pose and fixture
  dimensions. **Verify that capture pose for real goal photos before deployment.**
- Open fingers extend approximately 115 mm below the palm: grasp height is
  table +129 mm; release is table +143 mm above the 22 mm tray rim. Transfer is
  table +290 mm. The actual grasp and release remain camera-dependent.
- These are native Apple M4 Pro / CGL measurements, not `rc-policy-v13` container
  or real-arm qualification. Startup/memory on judged hardware remain unmeasured.
- `load()` requires `config.json` and `calibration.npz` from `/weights` (or the
  explicit local `RC_WEIGHTS_DIR` override). Missing, empty or malformed snapshots
  fail loading. The snapshot supplies the actual waypoint heights, control timing
  and goal-camera capture joints. There is no default-parameter fallback.
- The repository root manifest still selects TeamPolicy. The standalone release
  has its own root manifest selecting `challenger:VisionIK`.

Historical grasp-only results: [original report](HISTORY-grasp-only.md) and
[180-step JSON](practice-report.json). They are superseded for the controller's
current behavior, and remain provenance for the original baseline.

## Reproduce locally

Task `eval/bolt-to-tray`; input commit
`c19452efecee822d84b6e32a4c5d4dbef91060e7`; owner Kazy; writable scope this directory.
Published participant pack: `f864e36a1fd1d948222db176a43043a7e3b8db03`.
Python 3.12.12, NumPy 2.4.6, OpenCV 4.13.0.92, MuJoCo 4.0.1, Pillow 13.0.0.
All work is local, with zero cloud spend.

From the repository root, export the standalone source and numeric calibration
snapshot. Set `pack` to the extracted current participant pack; install its
engine/runner dependencies with `uv sync --python 3.12` in each directory first.
The exporter refuses to overwrite an existing release directory. It copies the
official self-test without changes and records SHA-256 hashes for every artifact.

```sh
pack=/absolute/path/reality-check-practice
release=/absolute/path/new-visionik-release
py="$pack/engine/.venv/bin/python"
"$py" -m unittest discover -s evaluation/challengers/vision_ik -v
"$py" evaluation/challengers/vision_ik/export_release.py --pack "$pack" --output "$release"
(cd "$release/code" && "$py" scripts/selftest.py --weights "$release/weights")
(cd "$pack/engine" && MUJOCO_GL=cgl exec .venv/bin/python -m rc_engine --tasks bolt_to_tray --host 127.0.0.1 --port 18483) &
engine_pid=$!
(cd "$release/code" && RC_WEIGHTS_DIR="$release/weights" exec "$py" -m rc_sdk --port 18486) &
policy_pid=$!
trap 'kill "$engine_pid" "$policy_pid" 2>/dev/null || true' EXIT
(cd "$pack/runner" &&  .venv/bin/python -m rc_runner.practice \
  --engine http://127.0.0.1:18483 --policy http://127.0.0.1:18486 \
  --tasks bolt_to_tray --seeds 0,2 --judged --scenario-seconds 60 \
  --max-steps 1200 --journal-dir "$release/journals") > "$release/report.json"
```

This runs the two bolt regression cases. Use `--seeds 0-3` to include the two
unsupported washer cases. Both bolt seeds have informed development now; neither
is an untouched validation seed. The runner prints the standard 90-second budget,
while the command enforces the team's conservative 60-second request cap.

The release snapshot is a scripted policy calibration, not a learned VLA or a
placeholder checkpoint. The official snapshot checker explicitly permits NPZ.
Upload `weights/` as the team-owned public ungated HF model and `code/` as the
standalone public GitHub repository; keep their immutable revisions available.

Control baseline verification: **12 challenger tests passed**; exported
actual-class organiser self-test **10 passed, ALL PASS**; repository `make check`
passed with **66 unit tests passed and 3 optional-dependency/data skips**. Release
verification additionally tests snapshot rejection and changed numeric parameters.
