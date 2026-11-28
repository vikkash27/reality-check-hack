"""Verify every paired receipt, then publish compact evidence and panel statistics."""

import argparse
import gzip
import json
from collections import Counter
from pathlib import Path
from statistics import mean, median

from panel import cases


def metrics(rows):
    arms = {}
    for arm in ("base", "candidate"):
        episodes = [p[arm] for p in rows]
        fixtures = [r for r in episodes if "small_bolt" in r["goals"]]
        reached = [
            r for r in fixtures if any(c["phase"] == "insert" for c in r["checkpoints"])
        ]
        upstream = Counter()
        for r in fixtures:
            if r in reached:
                continue
            phases = [
                s.split("/")[1] for _, s in r["stages"] if "bolt" in s and "/" in s
            ]
            phases = [s for s in phases if s != "failed"]
            upstream[phases[-1] if phases else "bolt skill never advanced"] += 1
        arms[arm] = {
            "completed": sum(r["success"] for r in episodes),
            "score_mean": round(mean(r["score"] for r in episodes), 3),
            "steps_mean": round(mean(r["steps"] for r in episodes), 2),
            "terminal_m16_seated": sum(
                r["goals"]["small_bolt"]["met"] for r in fixtures
            ),
            "m16_fixture_cases": len(fixtures),
            "reached_insert": len(reached),
            "upstream_last_observed_phase": dict(upstream),
            "correct_tip_in_jaws_at_insert": sum(
                any(
                    c["phase"] == "insert"
                    and -85 <= c["tip_palm_mm"][0] <= -20
                    and abs(c["tip_palm_mm"][1]) <= 10
                    and 90 <= c["tip_palm_mm"][2] <= 165
                    for c in r["checkpoints"]
                )
                for r in reached
            ),
            "corrections": sum(
                any(c.get("measured_tip_mm") for c in r["checkpoints"])
                for r in fixtures
            ),
            "any_insertion_fixture_contact": sum(
                r.get("bolt_fixture_steps", 0) > 0 for r in fixtures
            ),
            "seated_nut_then_touched_during_bolt": sum(
                r["partner_contacts"] > 0 for r in fixtures
            ),
            "lost_ever_seated_nut": sum(
                "nut" in r["first_met"] and not r["goals"]["nut"]["met"]
                for r in fixtures
            ),
            "decoy_violation_episodes": sum(bool(r["violations"]) for r in episodes),
            "protective_stops": sum(bool(r["stop"]) for r in episodes),
            "maximum_peaks": {
                k: round(max(r["safety"][k] for r in episodes), 3)
                for k in episodes[0]["safety"]
            },
            "clamped_or_scaled_episodes": sum(
                any(r["clamps"].values()) for r in episodes
            ),
            "max_wrong_part_motion_mm": max(
                (
                    v
                    for r in episodes
                    for k, v in r["max_part_motion_mm"].items()
                    if k not in r["goals"]
                ),
                default=0,
            ),
            "act_seconds_max": max(r["act_s"] for r in episodes),
        }

    def case(r):
        return [r["base"]["route"], r["base"]["seed"]]

    paired_done = [
        r for r in rows if r["base"]["success"] and r["candidate"]["success"]
    ]
    return {
        "conditions": len(rows),
        "families": len({r["base"]["seed"] for r in rows}),
        "arms": arms,
        "identical_actions": sum(
            r["base"]["actions"] == r["candidate"]["actions"] for r in rows
        ),
        "gained": [
            case(r)
            for r in rows
            if not r["base"]["success"] and r["candidate"]["success"]
        ],
        "lost": [
            case(r)
            for r in rows
            if r["base"]["success"] and not r["candidate"]["success"]
        ],
        "common_completions": len(paired_done),
        "common_completion_step_delta_median": median(
            r["candidate"]["steps"] - r["base"]["steps"] for r in paired_done
        )
        if paired_done
        else None,
        "changed_actions": [
            case(r) for r in rows if r["base"]["actions"] != r["candidate"]["actions"]
        ],
    }


def publish(panel, source, output):
    pairs = []
    for route, seed, room, yaw in cases(panel):
        name = f"{seed}-{route}.json"
        pair = json.loads((source / name).read_text())
        for arm in ("base", "candidate"):
            r = pair[arm]
            assert (r["route"], r["seed"], r["room"], r["yaw"]) == (
                route,
                seed,
                room,
                yaw,
            )
            assert 1 <= r["steps"] <= 1200
            assert r["success"] or r["stop"] or r["steps"] == 1200
        for k in ("state", "images", "instruction"):
            assert pair["base"][k] == pair["candidate"][k], (name, k)
        pairs.append(pair)
    assert len(pairs) == len(list(source.glob("*.json"))) - 1
    output.mkdir(parents=True, exist_ok=True)
    receipt = json.loads((source / "launch.json").read_text())
    (output / f"{panel}-launch.json").write_text(json.dumps(receipt, indent=2) + "\n")
    lines = [json.dumps(p, separators=(",", ":")) for p in pairs]
    (output / f"{panel}-pairs.jsonl.gz").write_bytes(
        gzip.compress(("\n".join(lines) + "\n").encode(), mtime=0)
    )
    if panel in ("fresh", "depth"):
        fresh = [p for p in pairs if 98172000 <= p["base"]["seed"] <= 98172099]
        controls = [p for p in pairs if p not in fresh]
        groups = {
            "fresh": fresh,
            "fresh_authored": [
                p
                for p in fresh
                if p["base"]["route"]
                in ("bolt_first", "nut_first", "crowded_bolt", "crowded_nut")
            ],
            "fresh_public_fixture": [
                p for p in fresh if p["base"]["route"] == "public"
            ],
            "fresh_public_tray": [p for p in fresh if p["base"]["route"] == "tray"],
            "controls": controls,
        }
    else:
        groups = {panel: pairs}
    (output / f"{panel}-summary.json").write_text(
        json.dumps({k: metrics(v) for k, v in groups.items()}, indent=2) + "\n"
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("panel", choices=("development", "fresh", "leaning", "depth"))
    cli.add_argument("source", type=Path)
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    publish(args.panel, args.source, args.output)
