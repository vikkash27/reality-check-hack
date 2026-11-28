"""Build byte-pinned stand-alone RGB, shipping and candidate participant trees."""
import argparse
import io
import json
from pathlib import Path
import shutil
import subprocess
import tarfile

HERE = Path(__file__).resolve().parent
SHIPPING = "7dc723c6ce81fac35d72a179f6be42bc5663d0c3"
OVERLAY = "5ee65e40d5bf6f3ab16800a587aed3b52e8e7fed"
RGB = "17e77e640fa8712f61efc6f17d18ff014274d061"


def export(root, arm):
    root.mkdir(parents=True, exist_ok=False)
    data = subprocess.check_output(["git", "archive", SHIPPING if arm == "shipping" else OVERLAY])
    with tarfile.open(fileobj=io.BytesIO(data)) as archive:
        archive.extractall(root, filter="data")
    if arm == "shipping":
        return
    (root / "rgb_readout.py").write_bytes(subprocess.check_output(
        ["git", "show", RGB + ":training/nut_perception/readout.py"]))
    (root / "edge_entry.py").write_text(
        "from rgb_readout import install\n"
        "from transfer_dispatch.policy import TransferDispatchPolicy\n\n"
        "install('rgb')\n")
    manifest = root / "manifest.json"
    value = json.loads(manifest.read_text())
    value["entry_point"] = "edge_entry:TransferDispatchPolicy"
    manifest.write_text(json.dumps(value, indent=2) + "\n")
    if arm == "candidate":
        shutil.copyfile(HERE / "edge_grasp.py", root / "edge_grasp.py")
        subprocess.run(["git", "apply", "--directory=.", str(HERE / "source.patch")], cwd=root, check=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("arm", choices=("rgb", "shipping", "candidate"))
    export(**vars(p.parse_args()))
