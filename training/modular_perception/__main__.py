import argparse
from pathlib import Path
from .dataset import build_snapshot

parser = argparse.ArgumentParser(description="Freeze completed perception shards")
parser.add_argument("--output", type=Path, required=True)
parser.add_argument("shards", type=Path, nargs="+")
args = parser.parse_args()
result = build_snapshot(args.shards, args.output)
print(result["counts"])
