"""Build a deterministic research export of the strict RGB baseline from exact stock Git bytes."""

import argparse
from io import BytesIO
import json
from pathlib import Path
import shutil
import subprocess
import tarfile

from .head import digest
from .panel import HERE, PLAN


def export(output, root, calibration):
    output.mkdir(parents=True, exist_ok=False)
    src, weights = output / "source", output / "weights"
    src.mkdir()
    weights.mkdir()
    with tarfile.open(
        fileobj=BytesIO(
            subprocess.check_output(["git", "archive", PLAN["baseline"]], cwd=HERE.parents[1])
        )
    ) as archive:
        archive.extractall(src, filter="data")
    package = src / "washer_correction"
    package.mkdir()
    (package / "__init__.py").touch()
    for filename in ("controller.py", "head.py", "rgb_policy.py"):
        shutil.copyfile(HERE / filename, package / filename)
    manifest = json.loads((src / "manifest.json").read_text())
    manifest["entry_point"] = "washer_correction.rgb_policy:RGBReleasePolicy"
    (src / "manifest.json").write_text(json.dumps(manifest, sort_keys=True) + "\n")
    frozen = json.loads((root / "frozen.json").read_text())
    if digest(root / "rgb_only.npz") != frozen["heads"]["rgb_only"]:
        raise ValueError("head mismatch")
    for file in calibration.iterdir():
        if file.is_file():
            shutil.copyfile(file, weights / file.name)
    shutil.copyfile(root / "rgb_only.npz", weights / "rgb_only.npz")
    shutil.copyfile(root / "frozen.json", weights / "frozen.json")
    inventory = {
        str(p.relative_to(output)): digest(p)
        for p in sorted(output.rglob("*"))
        if p.is_file()
    }
    (output / "inventory.json").write_text(
        json.dumps(inventory, sort_keys=True, indent=2) + "\n"
    )
    return digest(output / "inventory.json")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("output", "root", "calibration"):
        p.add_argument(name, type=Path)
    a = p.parse_args()
    print(export(a.output, a.root, a.calibration))
