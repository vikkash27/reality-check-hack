"""Matching, completion and pre-contact motion checks for the follow-up bank."""
import argparse
import json
from pathlib import Path


TARGETS = {"near", "far"}
CONTROLS = {"bolt_to_tray", "bolt_and_nut_to_fixture"}


def tag(row):
    return (row["seed"], row["case"])


def as_index(report):
    rows = {tag(row): row for row in report["cases"]}
    if len(rows) != len(report["cases"]):
        raise ValueError("Duplicate outcome")
    return rows


def safety_summary(rows):
    if not all("robot_safety" in row for row in rows.values()):
        return None

    def extreme(selector, function):
        row = function(rows.values(), key=lambda item: selector(item["robot_safety"])["value"])
        return dict(key=tag(row), **selector(row["robot_safety"]))

    sample = next(iter(rows.values()))["robot_safety"]
    totals = {
        key: sum(row["clamps"].get(key, 0) for row in rows.values())
        for key in ("joint_clamp", "tcp_speed", "elbow_speed")
    }
    return dict(
        peaks={key: extreme(lambda audit: audit["step_mean_peaks"][key], max)
               for key in sample["step_mean_peaks"]},
        max_flange=extreme(lambda audit: audit["flange_peak_m_s"], max),
        min_box=extreme(lambda audit: audit["box_margin_min_m"], min),
        min_joint={key: extreme(lambda audit: audit["joint_margins_min_deg"][key], min)
                   for key in sample["joint_margins_min_deg"]},
        force_momentum_power_crossings=[
            dict(key=tag(row), metric=metric, **event)
            for row in rows.values()
            for metric, event in row["robot_safety"]["threshold_crossings"].items()
        ],
        protective_stops=[dict(key=tag(row), **row["robot_safety"]["protective_stop"])
                          for row in rows.values() if row["robot_safety"]["protective_stop"]],
        clamp_or_scale_counts=totals,
        largest_commanded_joint_increment_rad=max(row["robot_safety"]["max_commanded_increment_rad"]
                                                   for row in rows.values()),
    )


def compare(frozen, candidate, split):
    a, b = as_index(frozen), as_index(candidate)
    if a.keys() != b.keys():
        raise ValueError("Unmatched cases")
    for key in a:
        for field in ("reset", "goal_sha256", "instruction", "goals", "spawn", "current_input_sha256"):
            if a[key][field] != b[key][field]:
                raise ValueError(f"{key} changed {field}")
        for row in (a[key], b[key]):
            if row["success"] and not all(v["released"] and v["at_rest"] and v["met"] for v in row["final"]):
                raise ValueError(f"{key} scored without a settled placement")
    positives = a.keys() if split == "regression" else [key for key in a if key[1] in TARGETS]
    negatives = sorted(key for key in a if key[1] not in (TARGETS | CONTROLS))
    hits = {}
    motion = []
    for key, row in sorted(b.items()):
        for skill, look in row["active_look"].items():
            start, end = look["start"], look.get("end", row["steps"])
            hits_during = [part for part, step in row["first_contact"].items() if start < step <= end]
            motion.append(dict(key=key, skill=skill, start=start, end=end, steps=end-start,
                               decision=look.get("decision"), contact=hits_during))
            hits[key] = bool(hits_during) or hits.get(key, False)
    return dict(
        split=split, pairs=len(a), valid_pairs=len(positives),
        frozen=sum(a[k]["success"] for k in positives),
        challenger=sum(b[k]["success"] for k in positives),
        gains=sorted(k for k in positives if b[k]["success"] and not a[k]["success"]),
        losses=sorted(k for k in positives if a[k]["success"] and not b[k]["success"]),
        wrong_contacts={label: [tag(row) for row in rows.values()
                                if set(row["first_contact"]) - set(row["goals"])]
                        for label, rows in (("frozen", a), ("challenger", b))},
        negative_contacts=[k for k in negatives if b[k]["first_contact"]],
        controls=[dict(key=k, success=[a[k]["success"], b[k]["success"]],
                       same_commands=a[k]["applied_sha256"] == b[k]["applied_sha256"])
                  for k in a if k[1] in CONTROLS],
        stops={label: [tag(row) for row in rows.values() if row["stops"]]
               for label, rows in (("frozen", a), ("challenger", b))},
        incident_cases={label: [tag(row) for row in rows.values()
                                if row["violations"] or row["decoy_moves"] or sum(row["clamps"].values())]
                        for label, rows in (("frozen", a), ("challenger", b))},
        active_contacts=sorted(k for k, hit in hits.items() if hit), observations=motion,
        max_native_s=[max(row["native_act_s"] for row in arm.values()) for arm in (a, b)],
        safety={name: safety_summary(rows) for name, rows in (("frozen", a), ("challenger", b))},
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("frozen", type=Path)
    parser.add_argument("candidate", type=Path)
    args = parser.parse_args()
    a, b = (json.loads(path.read_text()) for path in (args.frozen, args.candidate))
    if a["split"] != b["split"]:
        raise ValueError("Reports must be on the same split")
    print(json.dumps(compare(a, b, a["split"]), indent=2))
