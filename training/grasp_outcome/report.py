"""Check frozen identities, hash-paired physics prefixes and terminal decisions."""

import argparse
import json
import statistics
from collections import Counter
from pathlib import Path

from training.playground_fit_data import sha256
from training.transfer_fit_data import read

from .common import HERE, cases
from .dataset import load_row, pair_packets
from .model import features, probability


def metrics(rows):
    pairs = [p for r in rows for p in r["pairs"] if p["attempt"] == 1]
    occupied = [p for p in pairs if p["acquired"]]
    empty = [p for p in pairs if not p["acquired"]]
    return {
        "episodes": len(rows),
        "covered": len(pairs),
        "total_closes": sum(r["attempts"] for r in rows),
        "total_verified": sum(len(r["pairs"]) for r in rows),
        "verified_retries_acquired": sum(
            p["acquired"] for r in rows for p in r["pairs"] if p["attempt"] > 1
        ),
        "occupied": len(occupied),
        "empty": len(empty),
        "retry_on_occupied": sum(p["decision"] == "retry" for p in occupied),
        "missed_retry": sum(p["decision"] != "retry" for p in empty),
        "completed": sum(r["success"] for r in rows),
        "terminals": dict(Counter(r["end"] for r in rows)),
        "any_wrong_contact": sum(bool(r["wrong_touched"]) for r in rows),
        "any_wrong_movement": sum(bool(r["wrong_moved"]) for r in rows),
        "violations": sum(bool(r["violations"]) for r in rows),
        "protective_stops": sum(bool(r["protective_stop"]) for r in rows),
        "retries": sum(r["retries"] for r in rows),
        "max_retries": max(r["retries"] for r in rows),
        "mean_score": statistics.mean(r["score"] for r in rows),
        "terminal_median_distance_m": statistics.median(
            r["terminal_distance_m"] for r in rows
        ),
        "direct_act_max_s": max(r["direct_act_s"] for r in rows),
        "load_max_s": max(r["load_s"] for r in rows),
        "rollout_s": sum(r["rollout_s"] for r in rows),
    }


def summarize(root, out, *, opening_replay=False):
    freeze = json.loads((HERE / "evidence/freeze.json").read_text())
    for f, expected in freeze["files"].items():
        if sha256(root / f) != expected:
            raise ValueError(f"Frozen input changed: {f}")
    if sha256(HERE / "protocol.json") != freeze["protocol_sha256"]:
        raise ValueError("Changed protocol")
    windows, arrays, _ = read([root / "flux-windows"])
    from training.transfer_fit import observation

    for window in windows:
        observation(window, arrays[window["file"]], "cpu")
    model = json.loads((root / "frozen/model.json").read_text())
    arms = ("executor", "handcrafted", "student")
    if opening_replay:
        arms += ("opening_only",)
    identical = 0
    physical, paired = [], []
    for seed, room, cond in cases("test"):
        rows = []
        for arm in arms:
            folder, r = load_row(root, "test", arm, seed, cond)
            if r["room"] != room or (
                arm in {"student", "opening_only"} and r["retries"] > 1
            ):
                raise ValueError("Protocol mismatch")
            first = [p for p in r["pairs"] if p["attempt"] == 1]
            if len(first) > 1:
                raise ValueError("Repeated initial verification")
            if first:
                pre, post = pair_packets(folder, first[0])
                x = features(pre, post)
                first[0]["opening_p"] = probability(model["opening_only"], x[:1])
                first[0]["paired_p"] = probability(model["paired"], x)
                retry_already_used = any(
                    t < first[0]["post_step"] and s == "retry" for t, s in r["stages"]
                )
                p_key = "opening_p" if arm == "opening_only" else "paired_p"
                mismatch = (first[0][p_key] >= 0.5) != (
                    first[0]["decision"] == "transfer"
                )
                if (
                    arm in {"student", "opening_only"}
                    and not retry_already_used
                    and mismatch
                ):
                    raise ValueError("Offline/online decisions disagree")
            rows.append(r)

        # Check the entire physical command prefix, including the interventions,
        # and identical rendered wire pairs before any controller can diverge.
        def key(r):
            return (
                r["reset_state"],
                r["reset_packet"],
                r["injected_ticks"],
                [
                    (
                        p["pair_sha256"],
                        p["state_hash"],
                        p["prefix_sha256"],
                        p["acquired"],
                    )
                    for p in r["pairs"]
                    if p["attempt"] == 1
                ],
            )

        if any(key(r) != key(rows[0]) for r in rows[1:]):
            raise ValueError(f"Unmatched verification inputs: {seed}/{cond}")
        if opening_replay:
            student, opening = rows[-2:]
            identical += all(
                student[k] == opening[k]
                for k in (
                    "issued_applied_sha256",
                    "applied_sha256",
                    "end",
                    "score",
                    "steps",
                    "stages",
                )
            )
        physical.extend(rows)
        paired.append(
            {
                "seed": seed,
                "room": room,
                "condition": cond,
                **{r["arm"]: r["end"] for r in rows},
            }
        )
    summary = {}
    for arm in arms:
        rows = [r for r in physical if r["arm"] == arm]
        summary[arm] = {
            "total": metrics(rows),
            "by_condition": {
                c: metrics([r for r in rows if r["condition"] == c])
                for c in sorted({r["condition"] for r in rows})
            },
            "by_target": {
                t: metrics([r for r in rows if r["target"] == t])
                for t in sorted({r["target"] for r in rows})
            },
        }
    student = [
        p
        for r in physical
        if r["arm"] == "student"
        for p in r["pairs"]
        if p["attempt"] == 1
    ]
    controls = {
        name: {
            "occupied_false_retries": sum(
                p["acquired"] and p[name] < 0.5 for p in student
            ),
            "empty_missed_retries": sum(
                not p["acquired"] and p[name] >= 0.5 for p in student
            ),
        }
        for name in ("opening_p", "paired_p")
    }
    data = {
        "physical": summary,
        "matched_cases": paired,
        "first_attempt_test_controls": controls,
        "flux_windows": dict(Counter(f"{w['split']}/{w['decision']}" for w in windows)),
    }
    if opening_replay:
        data["posthoc_opening_replay"] = {
            "matched_trials": len(paired),
            "identical_full_command_streams_and_terminals": identical,
        }
    out.mkdir(parents=True, exist_ok=True)
    (out / "physical.jsonl").write_text(
        "".join(json.dumps(r, sort_keys=True) + "\n" for r in physical)
    )
    (out / "summary.json").write_text(json.dumps(data, indent=2) + "\n")
    for a in arms:
        print(a, summary[a]["total"])
    print(controls, data["flux_windows"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--opening-replay", action="store_true")
    a = p.parse_args()
    summarize(a.root, a.out, opening_replay=a.opening_replay)
