# VisionIK scripted bolt and washer policy

Standalone Reality Check schema-3 policy, entry point `challenger:VisionIK`.
Uses OpenCV and NumPy for camera localization and UR12e inverse kinematics.
It consumes instruction, current/goal RGB views and proprioception only.

Team source: https://github.com/vikkash27/reality-check-hack
This washer candidate uses a new local schema-2 calibration snapshot; it has not
been uploaded. The previously published schema-1 snapshot retains bolt-only behavior.
See [ATTRIBUTION.md](ATTRIBUTION.md) for official-pack provenance and notices.

Load the matching public HF snapshot into `/weights`, or set `RC_WEIGHTS_DIR`
explicitly for local development. `config.json` and `calibration.npz` are required;
missing or malformed calibration fails loading. The numeric snapshot controls
waypoint heights, timing, increment bounds and goal-camera capture calibration.
Schema 2 also supplies the washer grasp/release heights and descent tolerance.
No network requests, downloads, installs or runtime writes are performed.

The washer candidate completed development seeds 1 and 3 in native simulator
diagnostics: 224/188 steps and 99.21/101.74 points. The input controller completed
bolt seeds 0 and 2 at 222/241 steps and 99.34/98.16 points. Consult the accompanying
validation report for the final candidate's paired regression results. These are
development cases, not held-out or judged-image results. Fixture-insertion and
hidden tasks remain unsupported or untested.

Goal-wrist localization assumes the published practice renderer's fixed capture
pose. This calibration needs verification for real goal photos before real-arm use.

Run the unchanged organiser self-test with Python 3.12 and the installed `rc_sdk`,
NumPy and OpenCV packages:

```sh
python scripts/selftest.py --weights /absolute/path/to/snapshot
```

The v13 judged image supplies these dependencies and the HTTP runtime. The root
manifest selects this controller directly; no install or Dockerfile is needed.
