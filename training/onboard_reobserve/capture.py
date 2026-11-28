"""Capture one already evaluated episode for deterministic cross-platform HTTP replay."""
import argparse
import gzip
import json
from pathlib import Path
from unittest.mock import patch

from evaluation.gemini_phase_planner import runner


def capture(root, row, dest):
    import os
    os.environ["RC_SAFETY_STOP"] = "enforce"
    os.environ["RC_WEIGHTS_DIR"] = str((root / "weights").resolve())
    act = runner.http_act
    with gzip.open(dest, "xt", compresslevel=2) as f:
        def record(client, obs, remaining):
            action, elapsed = act(client, obs, remaining)
            f.write(json.dumps([obs, action], separators=(",", ":")) + "\n")
            return action, elapsed

        with patch.object(runner, "http_act", record), runner.policy_endpoint(root / "student") as (p,c,_):
            result = runner.run_episode(runner.engine.load(), c, p, case_id="public",
                                        seed=row["seed"], room=row["room"], condition=row["condition"])
        assert result["actions"] == row["actions"] and result["initial_state"] == row["initial_state"]


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    for name in ("root", "row", "dest"):
        cli.add_argument(name, type=Path)
    args = cli.parse_args()
    capture(args.root, json.loads(args.row.read_text()), args.dest)
