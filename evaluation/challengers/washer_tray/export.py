"""Export an isolated candidate using tracked files from the pinned VisionIK release."""
import argparse
import io
import json
from pathlib import Path
import shutil
import subprocess
import tarfile
import tempfile

from evaluation.kazy_release import CODE, MODEL, verify

ROOT = Path(__file__).resolve().parents[3]


def export(destination, release):
    verify(release)
    if destination.exists():
        raise ValueError("Choose a new export directory.")
    destination.parent.mkdir(parents=True, exist_ok=True)
    names = ["challenger.py", "kinematics.py", "vision.py", "tray.py", "parameters.py", "ATTRIBUTION.md", "scripts"]
    archive = subprocess.check_output(["git", "-C", release / "code", "archive", CODE, *names])
    with tempfile.TemporaryDirectory(dir=destination.parent) as temporary:
        stage = Path(temporary) / "candidate"
        stage.mkdir()
        with tarfile.open(fileobj=io.BytesIO(archive)) as stream:
            stream.extractall(stage, filter="data")
        shutil.copyfile(Path(__file__).with_name("washer.py"), stage / "washer.py")
        manifest = {"entry_point":"washer:WasherTray", "schema_version":3, "contract":"v0"}
        (stage / "manifest.json").write_text(json.dumps(manifest) + "\n")
        stage.rename(destination)
    return destination


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--release", type=Path, default=ROOT / ".local/releases/kazy" / f"{CODE}-{MODEL}")
    args = parser.parse_args()
    print(export(args.destination, args.release))
