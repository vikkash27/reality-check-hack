import json
import sys
from pathlib import Path

from .collect import branch

if __name__ == "__main__":
    dest = Path(sys.argv[1])
    failed = []
    for seed in map(int, sys.argv[2:]):
        try:
            r = branch(seed, dest)
            print(seed, r["windows"], r.get("lift_m"), flush=True)
        except (AssertionError, ValueError) as exc:
            dest.mkdir(parents=True, exist_ok=True)
            with (dest / f"{seed}.error.json").open("x") as f:
                json.dump({"seed": seed, "error": repr(exc)}, f)
            failed.append((seed, repr(exc)))
    print("errors", failed, flush=True)
