"""Evaluate the frozen release gates from terminal case receipts."""
import argparse
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path


LIMITS = {"tcp_force_n": 150., "momentum_kg_m_s": 25., "power_w": 300.}


def rows(paths):
    found = {}
    for folder in paths:
        for file in sorted(folder.rglob("*.json")):
            if file.name in ("launch.json", "summary.json"):
                continue
            data = json.loads(file.read_text())
            row = data.get("row", data.get("metrics", data))
            if isinstance(row, dict) and {"ordinal", "task", "score", "steps"} <= set(row):
                key = int(row["ordinal"])
                if key in found:
                    raise ValueError(f"Repeated case {key} in supplied receipts")
                found[key] = dict(row, receipt_sha256=sha256(file.read_bytes()).hexdigest())
    return found


def incidents(row):
    warnings = []
    if row.get("enforced_protective_stop") or row.get("protective_stop") or row.get("stop"):
        warnings.append("protective_stop")
    if row.get("first_dynamic_force_notice"):
        warnings.append("dynamic_force_notice")
    peaks = row.get("safety_peaks") or {}
    warnings += [kind for kind, limit in LIMITS.items() if peaks.get(kind, 0) > limit]
    clamps = row.get("clamps") or {}
    if row.get("failure_code") or row.get("actions_clamped", 0) or any(clamps.values()):
        warnings.append("policy_failure_or_clamp")
    if any(row.get("terminal") == value for value in ("act_budget_exceeded", "policy_timeout", "infra_error")):
        warnings.append("runtime_failure")
    act = row.get("act", {})
    timing = act.get("total_s", act.get("used_seconds")) if isinstance(act, dict) else None
    if timing is not None and timing >= 60:
        warnings.append("act_budget")
    return sorted(set(warnings))


def summarize(found, spec):
    families = defaultdict(list)
    for i, case in enumerate(spec["cases"], 1):
        row = found.get(i)
        if row is not None and (row["task"] != case["task"] or int(row["seed"]) != int(case["seed"])):
            raise ValueError(f"Case {i} differs from the scorecard")
        families[case["task"]].append((i, case, row))
    result = {}
    for family, cases in families.items():
        completed = [row for _, _, row in cases if row is not None]
        result[family] = dict(present=len(completed), expected=len(cases),
                              settled=sum(bool(row.get("success")) for row in completed),
                              mean_score=(sum(float(row["score"]) for row in completed) / len(cases)
                                          if len(completed) == len(cases) else None),
                              weight=float(cases[0][1]["weight"]), segment=cases[0][1]["segment"],
                              missing=[number for number, _, row in cases if row is None],
                              incidents=[dict(ordinal=row["ordinal"], problems=incidents(row))
                                         for row in completed if incidents(row)])
    complete = all(x["present"] == x["expected"] == 4 for x in result.values())
    weighted = (sum(x["mean_score"] * x["weight"] for x in result.values()) /
                sum(x["weight"] for x in result.values())) if complete else None
    return dict(families=result, complete=complete, weighted=weighted,
                meets_terminal_gate=bool(complete and weighted >= 80 and all(
                    x["settled"] >= (4 if x["segment"] == "public" else 3) and not x["incidents"]
                    for x in result.values())))


def compare(control, candidate):
    matched, different_renderer_or_inputs = [], []
    for key in sorted(control.keys() & candidate.keys()):
        fields = ("initial_physics_sha256", "initial_observation_sha256", "reset_cameras_sha256")
        if all(control[key].get(field) is not None and control[key][field] == candidate[key].get(field)
               for field in fields):
            matched.append(key)
        else:
            different_renderer_or_inputs.append(key)
    return dict(matched=matched, different_renderer_or_inputs=different_renderer_or_inputs,
                gains=[i for i in matched if candidate[i].get("success") and not control[i].get("success")],
                losses=[i for i in matched if control[i].get("success") and not candidate[i].get("success")])


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("suite", type=Path)
    cli.add_argument("--control", type=Path, action="append", default=[])
    cli.add_argument("--candidate", type=Path, action="append", default=[])
    args = cli.parse_args()
    suite = json.loads(args.suite.read_text())
    baseline, trial = rows(args.control), rows(args.candidate)
    print(json.dumps(dict(control=summarize(baseline, suite), candidate=summarize(trial, suite),
                          paired=compare(baseline, trial)), indent=2))
