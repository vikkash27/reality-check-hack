"""Check the full frozen panel and retain terminal evidence for every pair."""
import argparse
import json
from pathlib import Path
from statistics import mean

from .bench import PANEL, PUBLIC, ROOMS


def compare(parent, candidate):
    for field in ("runtime", "weights", "safety", "opencv"):
        if parent[field] != candidate[field]:
            raise ValueError(f"unmatched runtime field {field}")
    if parent["source"] == candidate["source"]:
        raise ValueError("identical participant sources")
    pairs = []
    for report in (parent, candidate):
        if [(r["seed"], r["variant"]) for r in report["rows"]] != PANEL:
            raise ValueError("incomplete or unexpected panel")
    for a, b in zip(parent["rows"], candidate["rows"]):
        for field in ("initial_state", "initial_images", "initial", "instruction", "room"):
            if a[field] != b[field]:
                raise ValueError(f"unpaired observation {field}")
        if a["room"] != ROOMS[(a["seed"] - 905610) % 4]:
            raise ValueError("unexpected room")
        if a["variant"] == "m36":
            sibling = pairs[-1]
            if (a["initial_state"] != sibling["initial_state"]
                    or a["initial"]["images"] != sibling["initial"]["images"]
                    or a["initial"]["proprio"] != sibling["initial"]["proprio"]
                    or a["initial"]["goal"] == sibling["initial"]["goal"]):
                raise ValueError("size siblings are not matched counterfactuals")
        pair = {k: a[k] for k in ("seed", "variant", "instruction", "room", "initial_state", "initial")}
        for label, row in (("shipping", a), ("challenger", b)):
            assert row["success"] or row["stop"] or row["steps"] == 1200
            assert row["joint_max_rad"] <= .050000001 and 0 <= min(row["grip_range"]) <= max(row["grip_range"]) <= 1
            if row["success"]:
                assert row["decoys_clear"] and row["hold_steps"] > 0
                for part, g in row["final"]["goals"].items():
                    assert g["met"] and g["released"] and g["at_rest"] and g["pose_ok"]
                    assert row["pinch_lift_mm"][part] > 20 and not g["wrong_seat"]
            keys = ("steps", "success", "score", "action_hash", "first_contact", "pinch_steps",
                    "pinch_lift_mm", "final", "decoys_clear", "hold_steps", "joint_max_rad",
                    "grip_range", "clamps", "stop", "safety_peaks", "in_process_act_s", "calls")
            pair[label] = {k: row[k] for k in keys}
            pair[label]["reason"] = row["reason"] or [s["reason"] for s in row["finished"] if s["reason"]]
            pair[label]["selection"] = row["selected"]
        if a["variant"] == PUBLIC:
            assert a["action_hash"] == b["action_hash"]
        pairs.append(pair)
    summary = {}
    for name in ("m24", "m36", PUBLIC):
        group = [p for p in pairs if p["variant"] == name]
        summary[name] = {"n": len(group)}
        for label in ("shipping", "challenger"):
            summary[name][label] = dict(completions=sum(p[label]["success"] for p in group),
                                        mean_score=round(mean(p[label]["score"] for p in group), 3))
    return dict(pack=parent["runtime"]["bundle_published_from"], runtime=parent["runtime"],
                opencv=parent["opencv"], weights=parent["weights"], safety=parent["safety"],
                shipping_source=parent["source"], challenger_source=candidate["source"],
                summary=summary, pairs=pairs)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("shipping", type=Path)
    cli.add_argument("challenger", type=Path)
    cli.add_argument("output", type=Path)
    a = cli.parse_args()
    result = compare(json.loads(a.shipping.read_text()), json.loads(a.challenger.read_text()))
    with a.output.open("x") as out:
        json.dump(result, out, indent=2, allow_nan=False)
        out.write("\n")
    print(json.dumps(result["summary"], indent=2))
