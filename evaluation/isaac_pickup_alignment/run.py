"""Reuse the verified Isaac launcher and cached L40S image for the prepared transfer pack."""

import argparse
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from infra.modal.isaac_randomized import PINNED, sha


def run(pack, out):
    here = Path(__file__).resolve().parent
    infra = here.parents[1] / "infra/modal"
    launcher = infra / "isaac_workcell.py"
    if sha(launcher) != PINNED[launcher.name]:
        raise ValueError("Unexpected sandbox launcher revision")
    with tempfile.TemporaryDirectory() as tmp:
        shutil.copy(launcher, tmp)
        shutil.copy(here / "isaac_worker.py", Path(tmp) / "isaac_workcell_worker.py")
        subprocess.run(
            [
                sys.executable,
                str(Path(tmp) / launcher.name),
                "--pack",
                str(pack),
                "--out",
                str(out),
                "--accept-nvidia-license",
            ],
            check=True,
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("pack", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--accept-nvidia-license", action="store_true", required=True)
    args = p.parse_args()
    run(args.pack, args.out)
