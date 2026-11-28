"""Audit all expected terminal records; quantify matched physical source swaps."""

import json
import os
from pathlib import Path

from .cases import development


def clean_placement(row):
    targets = {g["part"] for g in row["final"]}
    return bool(
        row["success"]
        and not row["stop"]
        and row["hold"] >= 6
        and not row["wrong_move_over_10mm"]
        and not row["violations"]
        and set(row["first_touch"]) == targets
        and all(g["met"] and g["released"] and g["at_rest"] for g in row["final"])
    )


def source_switch(pair):
    return (
        all(
            r["plan"]
            and r["plan"][0]["nearest"] == r["goals"][0][0]
            and set(r["first_touch"]) == {r["goals"][0][0]}
            and not r["wrong_move_over_10mm"]
            and not r["stop"]
            and r["max_move_mm"][r["goals"][0][0]] > 10
            for r in pair
        )
        and pair[0]["applied_sha256"] != pair[1]["applied_sha256"]
    )


def compile_report(run):
    freeze = json.loads((run / "freeze.json").read_bytes())
    fit = json.loads((run / "fit.json").read_bytes())
    rows = []
    for c in development():
        reset = {}
        goals = {}
        for arm in freeze["arms"]:
            for v in range(2 if "xy" in c else 1):
                r = json.loads(
                    (run / f"development/{arm}-{c['seed']}-{v}.json").read_bytes()
                )
                assert r["case"] == c and r["arm"] == arm and r["variant"] == v
                for k in ["physics", "images", "proprio"]:
                    assert reset.setdefault(k, r["reset"][k]) == r["reset"][k]
                assert goals.setdefault(v, r["reset"]["goal"]) == r["reset"]["goal"]
                assert r["steps"] == 1200 or r["success"] or r["stop"]
                rows.append(r)
        assert len(set(goals.values())) == len(goals)
        assert reset["physics"] not in {x["reset"] for x in fit["rows"]}
    counts = {}
    for arm in freeze["arms"]:
        subset = [r for r in rows if r["arm"] == arm]
        source = [r for r in subset if r["case"]["family"] == "tray"]
        groups = [
            [r for r in source if r["seed"] == c["seed"]] for c in development()[:3]
        ]
        targets = lambda r: {x[0] for x in r["goals"]}
        counts[arm] = dict(
            source_completed=sum(r["success"] for r in source),
            source_trials=len(source),
            source_clean=sum(clean_placement(r) for r in source),
            source_selected=sum(
                bool(r["plan"] and r["plan"][0]["nearest"] in targets(r))
                for r in source
            ),
            pairs_both_placed=sum(
                all(clean_placement(r) for r in pair) for pair in groups
            ),
            physical_switches=sum(source_switch(pair) for pair in groups),
            pocket=sum(r["success"] for r in subset if r["case"]["family"] == "pocket"),
            public=sum(r["success"] for r in subset if "xy" not in r["case"]),
            stops=sum(bool(r["stop"]) for r in subset),
            decoy_contacts=sum(
                bool(set(r["first_touch"]) - targets(r)) for r in subset
            ),
            decoy_displacement_gt10=sum(
                bool(r["wrong_move_over_10mm"]) for r in subset
            ),
            decoy_seat_violations=sum(bool(r["violations"]) for r in subset),
            max_native_act_s=max(r["native_act_s"] for r in subset),
            max_load_s=max(r["load_s"] for r in subset),
        )

    def actions_match(a, b, kind):
        return sum(
            r["applied_sha256"] == s["applied_sha256"]
            for r, s in zip(
                [r for r in rows if r["arm"] == a and kind(r)],
                [r for r in rows if r["arm"] == b and kind(r)],
            )
        )

    return dict(
        arms=counts,
        equal_old_updated_commands=actions_match("old", "updated", lambda r: True),
        equal_rgb_updated_commands=actions_match("rgb", "updated", lambda r: True),
        equal_prior_updated_public=actions_match(
            "prior", "updated", lambda r: "xy" not in r["case"]
        ),
        measured_eval_episode_seconds=sum(r["elapsed_s"] for r in rows),
    ), rows


if __name__ == "__main__":
    run = Path(os.environ["DEX12_RUN"])
    summary, rows = compile_report(run)
    (run / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    with (run / "terminal.jsonl").open("w") as f:
        for row in rows:
            f.write(json.dumps(row, separators=(",", ":")) + "\n")
