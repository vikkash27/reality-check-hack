"""Diagnose the public smoke cases using evaluator-only pad and bolt positions."""

import argparse
import gzip
import json
import math
from pathlib import Path

SEEDS = (7942100, 7942104, 7942106)


def sample(series, step):
    error = series[step - 1][7]  # world-space pad midpoint relative to bolt body
    return {
        "step": step,
        "lateral_mm": 1000 * math.hypot(*error[:2]),
        "height_mm": 1000 * error[2],
    }


def compare(folder):
    results = []
    for seed in SEEDS:
        groups = {}
        rows = {}
        for arm in ("act", "recorded"):
            path = folder / f"{seed}-{arm}.json"
            meta = json.loads(path.read_bytes())
            rows[arm] = json.loads(
                gzip.decompress(path.with_suffix(".json.gz").read_bytes())
            )["rows"]
            close = meta["events"]["close"]
            groups[arm] = {
                "first_close": sample(rows[arm], close) if close else None,
                "first_pad": meta["events"]["pad"],
                "first_two_pad": meta["events"]["two_pad"],
                "handoff": meta["events"]["handoff"],
                "success": meta["success"],
                "stop": meta["stop"],
            }
        offset = next(
            (
                i
                for i, (a, b) in enumerate(zip(rows["act"], rows["recorded"]), 1)
                if math.dist(a[7], b[7]) > 0.020
            ),
            None,
        )
        ref = groups["recorded"]["first_close"]["step"]
        results.append(
            {
                "seed": seed,
                "first_relative_pad_position_difference_over_20mm": offset,
                "at_recorded_first_close": {k: sample(r, ref) for k, r in rows.items()},
                "outcomes": groups,
            }
        )
    return results


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    print(json.dumps(compare(**vars(p.parse_args())), indent=2))
