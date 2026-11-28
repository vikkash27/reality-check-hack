"""Audit the matched controls and evaluate the frozen DEX-12 screening rule."""

import argparse
import json
import statistics
from pathlib import Path

from training.grey_kit_adapter.prepare import CASES, MANIFEST, write


def summarize(folder):
    report = json.loads((folder / "report.json").read_text())
    trials = json.loads((folder / "episodes.json").read_text())
    launch = json.loads((folder / "launch.json").read_text())
    assert launch["dataset"] == report["recipe"]["dataset"] == MANIFEST
    log = (folder / "stdout.log").read_text()
    test_pass = "ALL PASS" in log.splitlines() and launch["exit"] == 0
    fits = report["training"]
    valid = {r[0] for r in report["rows"] if r[2] == "validation"}
    largest = max(len(fit["parents"]) for fit in fits.values())
    learned = f"flux{largest}"
    arms = ("classical", "flux2", learned)
    sizes = (2, 10, largest)
    off = report["offline"]
    assert len(valid) == 12 and not (set(fits[learned]["parents"]) & valid)
    for n in sizes:
        assert (
            fits[learned]["parents"][:n]
            == fits[f"flux{n}"]["parents"]
            == fits[f"state{n}"]["parents"]
        )
    for data in off.values():
        assert set(data["per_parent"]) == valid
    results = {}
    for task, seed, room in CASES:
        pairs = [r for r in trials if r["seed"] == seed]
        if not pairs:
            continue
        assert all(r["task"] == task and r["room"] == room for r in pairs)
        assert len({(r["reset"], r["observation_sha256"]) for r in pairs}) == 1
        assert len({r["arm"] for r in pairs}) == len(pairs)
        for r in pairs:
            if r["arm"] != "classical":
                assert (
                    r["predictions"] and max(p["step"] for p in r["predictions"]) < 24
                )
        results[f"{task}:{seed}"] = {
            r["arm"]: {
                k: r[k]
                for k in (
                    "success",
                    "score",
                    "steps",
                    "stop",
                    "first_close",
                    "first_contact",
                    "policy_s",
                )
            }
            for r in pairs
        }
    complete = len(results) == len(CASES) and all(
        set(p) == set(arms) for p in results.values()
    )
    summary = {}
    if complete:
        for arm in arms:
            rows = [p[arm] for p in results.values()]
            summary[arm] = {
                "completed": sum(r["success"] for r in rows),
                "cases": len(rows),
                "mean_score": statistics.mean(r["score"] for r in rows),
                "max_policy_s": max(r["policy_s"] for r in rows),
            }
    offline_pass = all(
        off[learned]["macro"]["moving_mae"] < off[k]["macro"]["moving_mae"]
        for k in ("hold", f"state{largest}")
    )
    physical_pass = complete and (
        summary[learned]["completed"],
        summary[learned]["mean_score"],
    ) > (summary["classical"]["completed"], summary["classical"]["mean_score"])
    stop_pass = complete and all(
        p[learned]["stop"] is None or p["classical"]["stop"] is not None
        for p in results.values()
    )
    small = off["flux2"]["per_parent"]
    large = off[learned]["per_parent"]
    deltas = {
        p: large[p]["moving_mae"] - small[p]["moving_mae"]
        for p in sorted(valid)
        if small[p]["moving"]
    }
    return {
        "sizes": {n: fits[f"flux{n}"]["windows"] for n in sizes},
        "validation_parents": len(valid),
        "validation_windows": sum(p["windows"] for p in large.values()),
        "moving_windows": sum(p["moving"] for p in large.values()),
        "moving_parents": len(deltas),
        "large_vs_small_moving_parent_mae_deltas": deltas,
        "large_better_parents": sum(d < 0 for d in deltas.values()),
        "offline": {k: v["macro"] for k, v in off.items()},
        "matched": results,
        "physical": summary,
        "gates": {
            "complete": complete,
            "selftest": test_pass,
            "moving_mae": offline_pass,
            "physical": physical_pass,
            "stops": stop_pass,
        },
        "advance": all((complete, test_pass, offline_pass, physical_pass, stop_pass)),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    write(args.folder / "summary.json", summarize(args.folder))
