"""Read only complete paired panels and emit the frozen comparison, including regression hashes."""

import argparse
import json
import statistics
from pathlib import Path

from .head import digest
from .panel import PLAN


def report(root):
    modes = ("scripted", "flux", "rgb", "rgb_only", "train_mean", "zero", "random")
    panel = {}
    paired = []
    for group in ("washer_test", "bolt_test", "fixture_test"):
        arms = modes if group == "washer_test" else ("scripted", "flux")
        for seed in PLAN[group]:
            runs = {}
            for mode in arms:
                p = root / mode / str(seed) / "result.json"
                r = json.loads(p.read_text())
                assert (r["group"], r["seed"], r["mode"]) == (group, seed, mode)
                runs[mode] = r
            assert len({r["initial"] for r in runs.values()}) == 1
            assert len({r["observation"].get("sha256") for r in runs.values()}) == 1
            fields = (
                "success",
                "score",
                "steps",
                "executed_actions",
                "protective_stop",
                "wrong_seats",
                "decoys_clear",
                "observation",
                "first_met",
                "loaded_head",
            )
            paired.append(
                dict(
                    group=group,
                    seed=seed,
                    room=runs["scripted"]["room"],
                    initial=runs["scripted"]["initial"],
                    runs={mode: {k: r[k] for k in fields} for mode, r in runs.items()},
                )
            )
        summary = {}
        subset = [p["runs"] for p in paired if p["group"] == group]
        for mode in arms:
            rows = [item[mode] for item in subset]
            changed = sum(
                r["executed_actions"] != pair["scripted"]["executed_actions"]
                for r, pair in zip(rows, subset)
            )
            summary[mode] = dict(
                placements=sum(int(r["success"]) for r in rows),
                count=len(rows),
                mean_score=statistics.mean(r["score"] for r in rows),
                changed_applied_traces=changed,
                protective_stops=sum(r["protective_stop"] is not None for r in rows),
                wrong_seats=sum(len(r["wrong_seats"]) for r in rows),
                decoy_violations=sum(not r["decoys_clear"] for r in rows),
                gains=sum(
                    r["success"] and not pair["scripted"]["success"]
                    for r, pair in zip(rows, subset)
                ),
                losses=sum(
                    not r["success"] and pair["scripted"]["success"]
                    for r, pair in zip(rows, subset)
                ),
            )
        panel[group] = summary
    ws = panel["washer_test"]
    improved = all(
        ws["flux"]["placements"] > ws[m]["placements"] for m in modes if m != "flux"
    )
    regression = all(
        panel[g]["flux"]["changed_applied_traces"] == 0
        for g in ("fixture_test", "bolt_test")
    )
    safety = all(
        not (
            case["runs"]["flux"]["protective_stop"]
            and not case["runs"]["scripted"]["protective_stop"]
        )
        and set(case["runs"]["flux"]["wrong_seats"])
        <= set(case["runs"]["scripted"]["wrong_seats"])
        and (
            case["runs"]["flux"]["decoys_clear"]
            or not case["runs"]["scripted"]["decoys_clear"]
        )
        for case in paired
    )
    return dict(
        comparison=panel,
        promote=improved and regression and safety,
        tests=dict(
            placement_gate=improved, regression_hash_gate=regression, safety_gate=safety
        ),
        frozen_sha256=digest(root / "frozen.json"),
        pairs=paired,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    result = report(args.root)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(json.dumps(result["comparison"], indent=2))
