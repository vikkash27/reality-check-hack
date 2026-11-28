"""Build a local participant overlay with unchanged, revision-pinned executors."""
import argparse
import io
import json
from pathlib import Path
import shutil
import subprocess
import tarfile

RAW = "7dc723c6ce81fac35d72a179f6be42bc5663d0c3"
CONTRAST = "785ce036d606b0a1c6498dcc0f044261c2a3a24e"
HERE = Path(__file__).resolve().parent


def export(run, arm):
    dst = run / arm
    dst.mkdir(parents=True, exist_ok=False)
    raw = subprocess.check_output(["git", "archive", RAW])
    with tarfile.open(fileobj=io.BytesIO(raw)) as archive:
        archive.extractall(dst, filter="data")
    if arm == "repaired":
        tray = "evaluation/challengers/goal_contrast_v2/tray_choice.py"
        (dst / "tray_choice.py").write_bytes(subprocess.check_output(["git","show", f"{CONTRAST}:{tray}"]))
        shutil.copyfile(HERE / "language.py", dst / "routing_language.py")
        shutil.copyfile(HERE / "routing_policy.py", dst / "routing_policy.py")
        manifest = json.loads((dst / "manifest.json").read_bytes())
        manifest["entry_point"] = "routing_policy:RoutingPolicy"
        (dst / "manifest.json").write_text(json.dumps(manifest) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("run", type=Path)
    p.add_argument("arm", choices=("raw", "repaired"))
    args = p.parse_args()
    export(args.run, args.arm)
