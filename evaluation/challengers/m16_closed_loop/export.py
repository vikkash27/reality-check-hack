"""Stage the exact champion with one held-tip hook in its M16 skill."""

import argparse
import shutil
import subprocess
import tarfile
from pathlib import Path

BASE = "7dc723c6ce81fac35d72a179f6be42bc5663d0c3"
HERE = Path(__file__).resolve().parent


def export(out, candidate):
    out.mkdir(parents=True, exist_ok=False)
    with subprocess.Popen(["git", "archive", BASE], stdout=subprocess.PIPE) as proc:
        with tarfile.open(fileobj=proc.stdout, mode="r|") as archive:
            archive.extractall(out, filter="data")
        if proc.wait():
            raise RuntimeError("champion archive failed")
    if candidate:
        path = out / "fixture" / "bolt.py"
        src = path.read_text()
        start = '        pose, step = obs["proprio"], obs["step"]'
        tip = "            goal = tip - rotation @ local_tip"
        assert src.count(start) == src.count(tip) == 1
        src = src.replace(
            start,
            "        from .held_tip import update\n        update(self, obs)\n" + start,
        )
        src = src.replace(
            tip,
            '            local_tip = getattr(self, "measured_tip", local_tip)\n' + tip,
        )
        path.write_text(src)
        shutil.copyfile(HERE / "held_tip.py", path.parent / "held_tip.py")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    parser.add_argument("--candidate", action="store_true")
    args = parser.parse_args()
    export(args.out, args.candidate)
