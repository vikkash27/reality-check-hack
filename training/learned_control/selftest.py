"""Stage an isolated research entry and run the unmodified organiser self-test."""

import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path

from tools.run_checks import is_full_pass, stage_sources


def run(weights):
    root = Path(__file__).resolve().parents[2]
    with tempfile.TemporaryDirectory() as work:
        stage = Path(work) / "source"
        stage_sources(root, stage)
        manifest = stage / "manifest.json"
        spec = json.loads(manifest.read_text())
        spec["entry_point"] = "training.learned_control.entry:WaypointPolicy"
        manifest.write_text(json.dumps(spec))
        proc = subprocess.run(
            [sys.executable, "scripts/selftest.py", "--weights", str(weights.resolve())],
            cwd=stage, text=True, capture_output=True,
        )
        sys.stderr.write(proc.stderr)
        print(proc.stdout, end="")
        return is_full_pass(proc.returncode, proc.stdout)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--weights", type=Path, required=True)
    sys.exit(0 if run(p.parse_args().weights) else 1)
