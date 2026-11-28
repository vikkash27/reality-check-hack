"""Stage only the frozen participant code and actual snapshot for the pack self-test."""

import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

from .common import HERE


def run(stage, model, calibration, pack):
    stage.mkdir(parents=True, exist_ok=False)
    src, weights = stage / "submission", stage / "weights"
    src.mkdir()
    archive = subprocess.check_output(["git", "archive", "c0e6445"])
    subprocess.run(["tar", "xf", "-", "-C", src], input=archive, check=True)
    package = src / "grasp_outcome"
    package.mkdir()
    for name in ("common.py", "model.py", "student.py", "protocol.json"):
        shutil.copy2(HERE / name, package / name)
    (package / "entry.py").write_text(
        "import json\nimport os\nfrom pathlib import Path\nfrom rc_sdk.policy import Policy\n"
        "from .student import build\n\nclass Student(Policy):\n"
        "    def load(self):\n"
        '        root = Path(os.environ.get("RC_WEIGHTS_DIR", "/weights"))\n'
        '        self.policy = build(json.loads((root / "model.json").read_text()))\n'
        "    def act(self, obs):\n        return self.policy.act(obs)\n"
    )
    manifest = json.loads((src / "manifest.json").read_text())
    manifest["entry_point"] = "grasp_outcome.entry:Student"
    (src / "manifest.json").write_text(json.dumps(manifest))
    shutil.copytree(calibration, weights)
    shutil.copy2(model, weights / "model.json")
    env = dict(
        os.environ, PYTHONPATH="", RC_SDK_DIR=str(pack.resolve() / "starter/rc_sdk")
    )
    result = subprocess.run(
        [sys.executable, src / "scripts/selftest.py", "--weights", weights],
        check=False,
        env=env,
        capture_output=True,
        text=True,
    )
    (stage / "selftest.log").write_text(result.stdout + result.stderr)
    print(result.stdout)
    if result.returncode or result.stdout.strip().splitlines()[-1] != "ALL PASS":
        raise RuntimeError(result.stderr or "Participant self-test did not pass")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("stage", "model", "calibration", "pack"):
        p.add_argument(arg, type=Path)
    a = p.parse_args()
    run(a.stage, a.model, a.calibration, a.pack)
