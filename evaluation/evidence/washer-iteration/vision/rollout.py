"""Run the frozen public development case in native MuJoCo with protective stops."""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import sys

from spatial_policy import SpatialPolicy

REFERENCE = Path(__file__).resolve().parents[2] / "release-2310"
sys.path.insert(0, str(REFERENCE))
from pure_run import development, run


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("weights", type=Path)
    parser.add_argument("teacher_report", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--layout", default="washer", choices=("washer", "mixed", "fixture", "tray"))
    args = parser.parse_args()
    if os.environ.get("RC_SAFETY_STOP") != "enforce":
        raise ValueError("Enable the organiser's protective stop")
    if args.output.exists():
        raise FileExistsError(args.output)
    os.environ["RC_WEIGHTS_DIR"] = str(args.weights.resolve())
    policy = SpatialPolicy()
    policy.load()
    checksum = sha256((args.weights / "weights.npz").read_bytes()).hexdigest()
    run(policy, checksum, development(args.teacher_report)[args.layout], args.output)


if __name__ == "__main__":
    main()
