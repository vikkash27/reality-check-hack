"""Check coverage, pairing and perturbation parity before summarising every terminal case."""
import argparse
from collections import Counter
import json
from pathlib import Path
from statistics import mean

from .export import HERE


def totals(rows):
    return dict(n=len(rows), placements=sum(r["success"] for r in rows),
                mean_score=round(mean(r["score"] for r in rows), 4),
                wrong_contact=sum(bool(r["wrong_parts_touched"]) for r in rows),
                wrong_move=sum(bool(r["wrong_parts_moved"]) for r in rows),
                stops=sum(bool(r["protective_stop"]) for r in rows),
                violations=sum(bool(r["violations"]) for r in rows),
                speed_scaled_steps=sum(r["clamps"].get(k, 0) for r in rows for k in ("tcp_speed","elbow_speed")),
                upstream_before_lift=sum("lift" not in {s for _, s in r["stages"]} for r in rows),
                max_http_s=max(r["http_total_s"] for r in rows),
                max_call_p95_s=max(r["http_p95_s"] for r in rows),
                max_load_s=max(r["load_s"] for r in rows),
                http_sum_s=round(sum(r["http_total_s"] for r in rows), 4))


def run(root, out):
    panel = json.loads((HERE / "panel.json").read_text())
    rows = []
    pairs = []
    for seed, room in panel["parents"]:
        for cond in panel["conditions"]:
            group = []
            for arm in panel["arms"]:
                row = json.loads((root / arm / f"{seed}-{cond}.json").read_text())
                assert (row["seed"], row["room"], row["condition"], row["arm"]) == (seed, room, cond, arm)
                assert row["end"] in ("done","step_limit","protective_stop","act_budget_exceeded")
                group.append(row)
            # Recovery policies may take different paths AFTER the first miss,
            # so later camera blackout call counts can differ by design.
            for key in ("initial_state", "initial_images", "instruction", "target", "injected_steps"):
                assert all(row[key] == group[0][key] for row in group), (key, seed, cond)
            rows.extend(group)
            pairs.append({r["arm"]: r for r in group})
    arms = panel["arms"]
    comparisons = {}
    for arm in arms:
        delta = Counter((p["student"]["success"],p[arm]["success"]) for p in pairs)
        comparisons[arm] = dict(wins=delta[True, False], losses=delta[False, True],
                                identical_commands=sum(p["student"]["applied_commands"] == p[arm]["applied_commands"]
                                                       for p in pairs))
    clean = [p["student"] for p in pairs if p["student"]["condition"].endswith("clean")]
    summary = dict(arms={arm: totals([p[arm] for p in pairs]) for arm in arms},
                   by_condition={cond: {arm: totals([p[arm] for p in pairs if p[arm]["condition"] == cond])
                                        for arm in arms} for cond in panel["conditions"]},
                   student_pairwise=comparisons, clean_head_retries=sum(r["planner_retries"] for r in clean),
                   fresh_state_hashes=len({r["initial_state"] for r in rows}),
                   fresh_image_hashes=len({r["initial_images"] for r in rows}),
                   elapsed_episode_sum_s=round(sum(r["elapsed_s"] for r in rows), 2))
    (out / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    (out / "episodes.jsonl").write_text("".join(json.dumps(r,separators=(",",":")) + "\n" for r in rows))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("results", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    run(args.results, args.out)
