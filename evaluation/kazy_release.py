"""Prepare the public VisionIK release at its verified revisions and serve local practice."""
import argparse
import hashlib
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from urllib.request import urlopen

CODE = "4437ceb9dcab7be8e8e52ee15bed89dd37d857a3"
MODEL = "ab823f483316f619f091c7a2201249b8ef1f5127"
MODEL_URL = "https://huggingface.co/Kazybek/dexterous-visionik-v1"
GIT_URL = "https://github.com/vikkash27/reality-check-hack"
HASHES = {
    ".gitattributes": "11ad7efa24975ee4b0c3c3a38ed18737f0658a5f75a0a96787b576a78a023361",
    "config.json": "1b26003df8de81bf0759dc4ce33142e23464eaf5350ada084bf5274695da6ef5",
    "calibration.npz": "a52fd0e9b106abe1fd365b623806644de684725c87555915fe491c435ce78060",
    "ATTRIBUTION.md": "2666253b3a1e2eaf3e88f7041b89d29564fe8c363da04d7a9653010359bf1a6d",
    "README.md": "1b7a11f955b906ccf60fc1a83440be4468b55c7b8288783da20a7f3076ae3159",
}


def verify(root):
    sha = subprocess.check_output(["git", "-C", str(root / "code"), "rev-parse", "HEAD"], text=True).strip()
    if sha != CODE:
        raise ValueError(f"Cached candidate differs from {CODE}")
    weights = root / "weights"
    if {p.name for p in weights.iterdir()} != HASHES.keys():
        raise ValueError("Cached calibration file list differs from the published release")
    for name, checksum in HASHES.items():
        if hashlib.sha256((weights / name).read_bytes()).hexdigest() != checksum:
            raise ValueError(f"Invalid cached calibration file: {name}")


def prepare(cache):
    cache.mkdir(parents=True, exist_ok=True)
    root = cache / f"{CODE}-{MODEL}"
    if not root.exists():
        with tempfile.TemporaryDirectory(dir=cache) as temporary:
            staging = Path(temporary) / "release"
            source = staging / "code"
            weights = staging / "weights"
            weights.mkdir(parents=True)
            subprocess.run(["git", "init", "-q", str(source)], check=True)
            subprocess.run(["git", "-C", str(source), "fetch", "-q", "--depth=1", GIT_URL, CODE], check=True)
            subprocess.run(["git", "-C", str(source), "checkout", "-q", "--detach", CODE], check=True)
            for name in HASHES:
                with urlopen(f"{MODEL_URL}/resolve/{MODEL}/{name}", timeout=30) as response:
                    (weights / name).write_bytes(response.read())
            verify(staging)
            try:
                staging.rename(root)
            except OSError:
                if not root.is_dir():
                    raise
    verify(root)
    return root


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8767)
    parser.add_argument("--engine", default="http://127.0.0.1:18091")
    args = parser.parse_args()
    root = prepare(Path(__file__).resolve().parents[1] / ".local/releases/kazy")
    os.execv(sys.executable, [sys.executable, "-m", "evaluation.bench_server", "--port", str(args.port),
             "--engine", args.engine, "--candidate-repo", str(root / "code"),
             "--candidate-revision", CODE, "--candidate-weights", str(root / "weights")])
