"""Export standalone Python source and the consumed numeric model snapshot."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess

import numpy as np

from parameters import load_parameters

HERE = Path(__file__).resolve().parent
RUNTIME_FILES = ("challenger.py", "kinematics.py", "vision.py", "tray.py",
                 "parameters.py", "manifest.json", "ATTRIBUTION.md")
ARRAYS = ("stage_heights", "goal_arm_q", "control")
CODE_README = """# VisionIK scripted bolt-to-tray policy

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
"""


def write_snapshot(directory, template=None):
    """Create real numeric policy parameters, then validate with runtime code."""
    root = Path(directory)
    root.mkdir(parents=True, exist_ok=True)
    values = json.loads((HERE / "release_template.json").read_text()) if template is None else template
    arrays = {key: np.array(values[key], dtype=np.float64) for key in ARRAYS}
    config = {key: value for key, value in values.items() if key not in ARRAYS}
    (root / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    np.savez(root / "calibration.npz", **arrays)
    load_parameters(root)


def export_release(output, pack):
    output, pack = Path(output).resolve(), Path(pack).resolve()
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite release directory {output}")
    starter = pack / "starter" / "scripts"
    for path in (starter / "selftest.py", starter / "make_example_weights.py", starter / "sample_obs"):
        if not path.exists():
            raise FileNotFoundError(f"Missing official self-test dependency: {path}")
    code, weights = output / "code", output / "weights"
    code.mkdir(parents=True)
    for name in RUNTIME_FILES:
        shutil.copy2(HERE / name, code / name)
    (code / "README.md").write_text(CODE_README)
    (code / "scripts").mkdir()
    for name in ("selftest.py", "make_example_weights.py"):
        shutil.copy2(starter / name, code / "scripts" / name)
    shutil.copytree(starter / "sample_obs", code / "scripts" / "sample_obs")
    write_snapshot(weights)
    shutil.copy2(HERE / "ATTRIBUTION.md", weights / "ATTRIBUTION.md")
    (weights / "README.md").write_text(
        "---\ntags:\n- robotics\n- reality-check\n- scripted-policy\n---\n\n"
        "# VisionIK numeric calibration\n\n"
        "Policy code: https://github.com/Kazybekkh/dexterous-visionik\n\n"
        "This is a scripted camera/IK controller calibration, not a learned VLA. "
        "The policy loads every numeric array from calibration.npz at startup. "
        "stage_heights sets nine palm waypoints in metres above the table; "
        "goal_arm_q sets the six-joint goal-camera capture calibration in radians; "
        "control sets waypoint tolerance, joint increment bound, chunk length, "
        "close/release dwell, timeout, grasp threshold and retry count.\n\n"
        "The configuration reproduces the controller calibrated on public bolt-to-tray "
        "seeds 0 and 2. Washer and fixture insertion instructions hold. Hidden tasks "
        "are untested. The goal capture pose is specific to the public practice "
        "renderer and requires verification for real goal photos.\n")
    try:
        revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=HERE, text=True).strip()
    except (OSError, subprocess.CalledProcessError):
        revision = "unknown"
    files = {str(path.relative_to(output)): hashlib.sha256(path.read_bytes()).hexdigest()
             for path in sorted(output.rglob("*")) if path.is_file()}
    report = {"input_git_revision": revision, "source_includes_worktree_changes": True,
              "entry_point": "challenger:VisionIK", "files_sha256": files}
    (output / "release.json").write_text(json.dumps(report, indent=2) + "\n")
    return code, weights


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True)
    parser.add_argument("--pack", required=True)
    args = parser.parse_args()
    code, weights = export_release(args.output, args.pack)
    print(json.dumps({"code": str(code), "weights": str(weights)}, indent=2))
