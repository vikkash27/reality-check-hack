"""Evaluate one exact direct-head checkpoint on the unmodified development washer."""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path

from direct_policy import DirectActor
from pure_run import development, run


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for key in ("weights","teacher","out"):
        p.add_argument(key,type=Path)
    args = p.parse_args()
    if os.environ.get("RC_SAFETY_STOP") != "enforce":
        raise ValueError("Enable native protective stops")
    if args.out.exists():
        raise FileExistsError(args.out)
    os.environ["RC_WEIGHTS_DIR"] = str(args.weights.resolve())
    actor = DirectActor()
    actor.load()
    cfg = json.loads((args.weights / "config.json").read_text())
    run(actor,cfg["direct_sha256"],development(args.teacher)["washer"],args.out)
