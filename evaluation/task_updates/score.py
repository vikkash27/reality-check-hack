"""Score paired goal changes and flag lost skills after an offline policy update."""

import argparse
import json
import math
import re
from collections import Counter
from pathlib import Path


def require(condition, message):
    if not condition:
        raise ValueError(message)


def contrast(goals):
    first, second = goals
    if len(first) == len(second) == 1:
        (part_a, seat_a), (part_b, seat_b) = first[0], second[0]
        if part_a != part_b and seat_a == seat_b:
            return "source"
        if part_a == part_b and seat_a != seat_b:
            return "destination"
    if len(first) > 1 and first != second and first == second[::-1]:
        return "order"
    raise ValueError("expected a single change of source, destination or order")


def clean_completion(row, spec):
    targets = [goal["part"] for goal in spec["goals"]]
    parts = {part["id"] for part in spec["parts"]}
    require(set(row["max_move_mm"]) == parts, "incomplete displacement record")
    require(
        all(math.isfinite(mm) and mm >= 0 for mm in row["max_move_mm"].values()),
        "invalid displacement",
    )
    require(
        0 < row["steps"] <= 1200
        and (row["success"] or row["stop"] or row["steps"] == 1200),
        "missing terminal result",
    )
    final = row["final"]
    require([g["part"] for g in final] == targets, "terminal record differs from goals")
    off_target = parts.difference(targets)
    touch = row["first_touch"]
    return (
        row["success"] is True
        and row["stop"] is None
        and row["order_ok"] is True
        and row["hold"] >= 6
        and not row["violations"]
        and not row["wrong_move_over_10mm"]
        and all(
            g["met"]
            and g["pose_ok"]
            and g["released"]
            and g["at_rest"]
            and not g["wrong_seat"]
            for g in final
        )
        and all(
            row["max_move_mm"][name] <= 10
            and row["contact_ticks"].get(name, 0) == 0
            and name not in touch
            for name in off_target
        )
        and targets[0] in touch
        and all(
            time > touch[targets[0]]
            for name, time in touch.items()
            if name != targets[0]
        )
    )


def score(freeze, evidence, new_family):
    expected = freeze["parents"]
    parents = evidence["parents"]
    require(
        len(expected) > 0 and len(expected) == len(parents), "incomplete parent panel"
    )
    require(
        set(freeze["arms"]) == {"champion", "challenger"},
        "expected before and after arms",
    )
    seen_seeds, seen_starts, counts = set(), set(), {}
    for layout, (protocol, parent) in enumerate(zip(expected, parents)):
        seed = protocol["seed"]
        require(
            parent["seed"] == seed and seed not in seen_seeds,
            "mismatched or repeated seed",
        )
        seen_seeds.add(seed)
        specs = protocol["cases"]
        require(len(specs) == 2, "expected two goal variants per layout")
        goals = [[[g["part"], g["seat"]] for g in spec["goals"]] for spec in specs]
        family = contrast(goals)
        require(parent["family"] == family, "family disagrees with frozen goals")
        require(set(parent["arms"]) == set(freeze["arms"]), "missing or extra arm")
        stats = counts.setdefault(
            family,
            Counter(
                parents=0,
                prior_pairs=0,
                updated_pairs=0,
                gained_requests=0,
                lost_requests=0,
                new_stops=0,
                gained_pairs=0,
                lost_pairs=0,
            ),
        )
        stats["parents"] += 1
        baseline_rows = parent["arms"]["champion"]["rows"]
        require(len(baseline_rows) == 2, "missing baseline request")
        resets = [r["reset"] for r in baseline_rows]
        for reset in resets:
            require(
                all(
                    re.fullmatch("[0-9a-f]{64}", reset[k])
                    for k in ("physics", "images", "proprio", "goal")
                ),
                "missing reset hash",
            )
        require(
            all(resets[0][k] == resets[1][k] for k in ("physics", "images", "proprio")),
            "goal variants must share a start",
        )
        require(
            resets[0]["physics"] not in seen_starts,
            "independent layouts repeat a start",
        )
        seen_starts.add(resets[0]["physics"])
        if family != "order":
            require(
                resets[0]["goal"] != resets[1]["goal"],
                "source/destination goal images must differ",
            )
        outcomes, switches = {}, {}
        for arm, field in (
            ("champion", "prior_pairs"),
            ("challenger", "updated_pairs"),
        ):
            rows = parent["arms"][arm]["rows"]
            require(len(rows) == 2, "missing goal variant")
            clean = []
            for variant, (row, spec) in enumerate(zip(rows, specs)):
                require(
                    (
                        row["arm"],
                        row["seed"],
                        row["room"],
                        row["layout"],
                        row["variant"],
                    )
                    == (arm, seed, protocol["room"], layout, variant),
                    "wrong episode or arm",
                )
                require(
                    row["instruction"] in spec["instructions"]
                    and row["goals"] == goals[variant],
                    "request disagrees with frozen task",
                )
                require(
                    row["reset"] == resets[variant],
                    "arms must receive identical observations",
                )
                require(
                    re.fullmatch("[0-9a-f]{64}", row["applied_sha256"]),
                    "missing action digest",
                )
                clean.append(clean_completion(row, spec))
            outcomes[arm] = clean
            switches[arm] = (
                all(clean) and rows[0]["applied_sha256"] != rows[1]["applied_sha256"]
            )
            stats[field] += int(switches[arm])
        stats["gained_pairs"] += int(
            switches["challenger"] and not switches["champion"]
        )
        stats["lost_pairs"] += int(switches["champion"] and not switches["challenger"])
        updated_rows = parent["arms"]["challenger"]["rows"]
        for i, (prior, updated) in enumerate(
            zip(outcomes["champion"], outcomes["challenger"])
        ):
            stats["gained_requests"] += int(updated and not prior)
            stats["lost_requests"] += int(prior and not updated)
            stats["new_stops"] += int(
                baseline_rows[i]["stop"] is None and updated_rows[i]["stop"] is not None
            )
    require(
        new_family in counts and len(counts) > 1, "need new-task and retention families"
    )
    return {"new_family": new_family, "by_family": counts}


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("freeze", type=Path)
    cli.add_argument("paired", type=Path)
    cli.add_argument(
        "--new-family", required=True, choices=("source", "destination", "order")
    )
    args = cli.parse_args()
    print(
        json.dumps(
            score(
                json.loads(args.freeze.read_bytes()),
                json.loads(args.paired.read_bytes()),
                args.new_family,
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
