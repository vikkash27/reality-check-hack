# VisionIK scripted bolt-to-tray policy

Standalone Reality Check schema-3 policy, entry point `challenger:VisionIK`.
Uses OpenCV and NumPy for camera localization and UR12e inverse kinematics.
It consumes instruction, current/goal RGB views and proprioception only.

Code: https://github.com/Kazybekkh/dexterous-visionik
Calibration: https://huggingface.co/Kazybek/dexterous-visionik-v1
See [ATTRIBUTION.md](ATTRIBUTION.md) for official-pack provenance and notices.

Load the matching public HF snapshot into `/weights`, or set `RC_WEIGHTS_DIR`
explicitly for local development. `config.json` and `calibration.npz` are required;
missing or malformed calibration fails loading. The numeric snapshot controls
waypoint heights, timing, increment bounds and goal-camera capture calibration.
No network requests, downloads, installs or runtime writes are performed.

The input controller completed public bolt-to-tray development seeds 0 and 2
in native practice: 222/241 steps and 99.34/98.16 points. These are development
cases, not held-out or judged-image results. Washer and fixture-insertion
instructions hold with an open gripper. Hidden tasks are untested.

Goal-wrist localization assumes the published practice renderer's fixed capture
pose. This calibration needs verification for real goal photos before real-arm use.

Run the unchanged organiser self-test with Python 3.12 and the installed `rc_sdk`,
NumPy and OpenCV packages:

```sh
python scripts/selftest.py --weights /absolute/path/to/snapshot
```

The v13 judged image supplies these dependencies and the HTTP runtime. The root
manifest selects this controller directly; no install or Dockerfile is needed.
