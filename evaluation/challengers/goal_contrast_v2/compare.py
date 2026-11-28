"""Reject incomplete/unmatched panels before computing physical contrast outcomes."""
import argparse
import json
from pathlib import Path


def first_touched(row):
    times = row["first_touch"]
    return sorted(n for n in times if times[n] == min(times.values())) if times else []


def collect(run, freeze):
    arms = list(freeze["arms"])
    parents, usage = [], []
    for layout, protocol in enumerate(freeze["parents"]):
        parent = dict(seed=protocol["seed"], family=("source", "destination", "order")[layout//2], arms={})
        common = None
        for arm in arms:
            rows = []
            for variant, spec in enumerate(protocol["cases"]):
                stem = run / f"{arm}-{layout}-{variant}"
                row = json.loads(stem.with_suffix(".json").read_text())
                meter = json.loads(stem.with_suffix(".usage").read_text())
                assert meter["exit"] == 0
                usage.append({**meter, "arm": arm, "layout": layout, "variant": variant})
                expected = [[g["part"], g["seat"]] for g in spec["goals"]]
                assert (row["arm"], row["layout"], row["variant"]) == (arm, layout, variant)
                assert (row["seed"], row["room"]) == (protocol["seed"], protocol["room"])
                assert row["goals"] == expected and row["instruction"] == spec["instructions"][0]
                assert row["success"] or row["steps"] == 1200 or row["stop"]
                if row["success"]:
                    assert all(g["met"] and g["released"] and g["at_rest"] and not g["wrong_seat"]
                               for g in row["final"])
                    assert row["hold"] >= 6 and row["order_ok"] and not row["stop"]
                initial = tuple(row["reset"][key] for key in ("physics", "images", "proprio"))
                if common is None:
                    common = initial
                assert initial == common, f"unmatched start {layout}/{arm}/{variant}"
                if arm != arms[0]:
                    assert row["reset"] == parent["arms"][arms[0]]["rows"][variant]["reset"]
                rows.append(row)
            a, b = rows
            expected_goal_change = layout < 4
            if expected_goal_change:
                assert a["reset"]["goal"] != b["reset"]["goal"], "missing contrasted goal photograph"
            both_first = all(first_touched(r) == [r["goals"][0][0]] for r in rows)
            both_moved = all(r["max_move_mm"][r["goals"][0][0]] > 10 for r in rows)
            both_success = all(r["success"] for r in rows)
            applied_switch = a["applied_sha256"] != b["applied_sha256"]
            if layout < 2:
                verified = both_first and both_moved and all(not r["wrong_move_over_10mm"] for r in rows)
            elif layout < 4:
                verified = both_success  # Same part released in two different scored destinations.
            else:
                verified = both_success and both_first
            parent["arms"][arm] = dict(rows=rows, goal_photos_differ=a["reset"]["goal"] != b["reset"]["goal"],
                                       applied_switch=applied_switch, both_first_contacts_correct=both_first,
                                       physical_switch=verified and applied_switch, both_success=both_success)
        parents.append(parent)
    return dict(launch=json.loads((run/"launch.json").read_text()), usage=usage, parents=parents)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("run", type=Path)
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    freeze = json.loads(Path(__file__).with_name("freeze.json").read_text())
    data = collect(args.run, freeze)
    with args.output.open("x") as f:
        json.dump(data, f, indent=2)
        f.write("\n")
