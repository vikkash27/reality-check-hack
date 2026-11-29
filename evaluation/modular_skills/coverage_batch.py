"""Plan, resume and report durable observation-only coverage panels."""
from __future__ import annotations

import argparse
from collections import Counter
import json
import re
from pathlib import Path

from .coverage import (
    DEFAULT_SEEDS, PUBLIC_SEEDS, PUBLIC_TASKS, file_hashes, object_hash, reduce_rows, sha, summarize,
)

LEGACY_HARNESS = {
    "coverage.py": "8213cfa0d58f13e252b34b71af8760802d9b13218d192a6407e64980b222edcf",
    "coverage_policy.py": "79aee9db0ab5f3c2aef373c34a9fc466ee36a11dd726bb5de4dfbc6a8f499953",
}

CPU_BASELINE_HARNESS = dict(
    LEGACY_HARNESS,
    **{"coverage.py": "2267d4004fbfe966bc987343844c9be819b7aff8aaa00585be21d28be4265b30"},
)

PRIORITY_HELD_OUT = (
    "ours_washer_on_b24", "ours_pocket_n24", "ours_n24_n36",
    "ours_tray_n36_hole_b24", "ours_b16_n24_ord_n",
)


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")
    temporary.replace(path)


def read(path):
    return json.loads(path.read_text())


def controller_identity(policy, weights, sdk, revision):
    manifest = read(policy / "manifest.json")
    if (manifest["schema_version"], manifest["contract"]) != (3, "v0"):
        raise ValueError("Entrant must declare schema 3 and contract v0")
    identity = {
        "kind": "observation_only_policy", "entry_point": manifest["entry_point"],
        "revision": revision, "files_sha256": file_hashes(policy),
        "weight_sha256": file_hashes(weights), "sdk_sha256": file_hashes(sdk / "rc_sdk", "*.py"),
    }
    if not identity["weight_sha256"] or not identity["sdk_sha256"]:
        raise ValueError("Expected frozen weights and official SDK files")
    identity["fingerprint_sha256"] = object_hash(identity)
    return identity


def trained_release(receipt_path, controller, weights):
    """Require certified production models and exact held-out validation for each head."""
    receipt = read(receipt_path)
    if (receipt["schema"] != "modular-trained-candidate-v1"
            or receipt["observation_only"] is not True
            or receipt["challenger_revision"] != controller["revision"]):
        raise ValueError("Receipt does not certify this frozen observation-only source")
    certified = {f"participant/{path}": digest for path, digest in controller["files_sha256"].items()}
    certified.update({f"weights/{path}": digest for path, digest in controller["weight_sha256"].items()})
    if certified != receipt["files"]:
        raise ValueError("Current source or weights differ from the frozen export receipt")
    manifest = read(weights / "modular_perception.json")
    snapshots = receipt["snapshot_sha256_by_kind"]
    validation = receipt["validation"]
    certificate = receipt["validation_certificate"]
    if (manifest["schema"] != "modular-perception-onnx-v1"
            or manifest["production_eligible"] is not True
            or manifest["snapshot_sha256"] != receipt["snapshot_sha256"]
            or manifest["snapshot_sha256_by_kind"] != snapshots
            or manifest["validation"] != validation
            or manifest["validation_certificate"] != certificate):
        raise ValueError("Expected verified validation for both exact production snapshots")
    def certified_asset(path, digest):
        return (isinstance(path, str) and isinstance(digest, str)
                and re.fullmatch(r"[0-9a-f]{64}", digest)
                and controller["weight_sha256"].get(path.removeprefix("weights/")) == digest)

    if not certified_asset(certificate["file"], certificate["sha256"]):
        raise ValueError("Validation certificate is missing from the exact frozen weight snapshot")
    training = {}
    for kind, metric, threshold in (
        ("segment", "metrics/mAP50(M)", 0.70), ("pose", "metrics/mAP50(P)", 0.60),
    ):
        descriptor = receipt["training"][kind]
        model = manifest[kind]
        if (descriptor["production_eligible"] is not True
                or descriptor["snapshot_sha256"] != snapshots[kind]
                or model["snapshot_sha256"] != snapshots[kind]
                or model["sha256"] != descriptor["onnx_sha256"]
                or model["source_checkpoint_sha256"] != descriptor["source_checkpoint_sha256"]
                or controller["weight_sha256"].get(model["file"]) != model["sha256"]):
            raise ValueError(f"{kind} is not the certified frozen production checkpoint")
        proof = validation[kind]
        images = proof["evaluated_images"]
        score = proof["metrics"].get(metric)
        if (proof["schema"] != "modular-perception-validation-v1" or proof["status"] != "PASS"
                or proof["task"] != kind or proof["split"] != "val" or proof["production_eligible"] is not True
                or proof["source_checkpoint_sha256"] != descriptor["source_checkpoint_sha256"]
                or proof["training_snapshot_sha256"] != snapshots[kind]
                or proof["validation_snapshot_sha256"] != certificate["snapshot_sha256"]
                or type(images) is not int or images < 1
                or images != certificate["heldout_images"] or proof["certified_heldout_images"] != images
                or not certified_asset(proof["receipt_file"], proof["receipt_sha256"])
                or not certified_asset(proof["training_proof_file"], proof["training_proof_sha256"])
                or type(score) not in (float, int) or not threshold < score <= 1):
            raise ValueError(f"{kind} lacks exact held-out {metric} strictly above {threshold:.2f}")
        training[kind] = descriptor
    return {
        "receipt_sha256": sha(receipt_path), "snapshot_sha256": receipt["snapshot_sha256"],
        "snapshot_sha256_by_kind": snapshots, "validation": validation,
        "validation_certificate": certificate, "training": training,
    }


def case_bank(bundle):
    manifest = read(bundle / "manifest.json")
    splits = {row["task_id"]: "train" if row["v1_split"] == "train" else "held_out"
              for row in manifest["tasks"]}
    tasks = (bundle / "packs/coverage/tasks.txt").read_text().split()
    if len(tasks) != len(set(tasks)) or set(tasks) != splits.keys():
        raise ValueError("Coverage task registry mismatch")
    if Counter(splits.values()) != {"train": 51, "held_out": 20}:
        raise ValueError("Expected 51 train and 20 held-out combinations")
    if any(splits.get(task) != "held_out" for task in PRIORITY_HELD_OUT):
        raise ValueError("Priority probe includes a training task")
    tasks = [*PRIORITY_HELD_OUT, *(t for t in tasks if t not in PRIORITY_HELD_OUT)]
    tasks.sort(key=lambda task: splits[task] == "train")
    seeds = DEFAULT_SEEDS
    if not set(seeds) <= set(manifest["reserved_seeds"]):
        raise ValueError("Coverage seed bank mismatch")
    public = [("public", task, seed) for task in PUBLIC_TASKS for seed in PUBLIC_SEEDS]
    coverage = [("coverage", task, seed) for seed in seeds for task in tasks]
    coverage.sort(key=lambda case: (
        not (case[1] in PRIORITY_HELD_OUT and case[2] in PUBLIC_SEEDS),
        splits[case[1]] == "train",
    ))
    return public + coverage, splits


def select(cases, splits, stage):
    if stage == "smoke":
        return [cases[0], next(case for case in cases if case[0] == "coverage" and case[2] == 900004)]
    if stage == "priority":
        return [case for case in cases if case[0] == "public" or
                (case[1] in PRIORITY_HELD_OUT and case[2] in PUBLIC_SEEDS)]
    if stage == "held-out":
        return [case for case in cases if case[0] == "public" or splits[case[1]] == "held_out"]
    return cases


def import_rows(spec, imports):
    """Import terminal rows from older journals only with matching frozen inputs."""
    eligible = {tuple(case) for case in spec["cases"]}
    imported = {}
    for directory in imports:
        old = read(directory / "run.json")
        for key in ("controller", "manifest_sha256", "coverage_pack_sha256"):
            if old[key] != spec[key]:
                raise ValueError(f"{directory}: mismatch in {key}")
        if old["protocol"] != "modular-coverage-physics-v1" or old["harness_sha256"] not in (spec["harness_sha256"], LEGACY_HARNESS):
            raise ValueError(f"{directory}: mismatched observation/action protocol source")
        for key, expected in spec["engine_identity"].items():
            if old["runtime"][key] != expected:
                raise ValueError(f"{directory}: mismatch in runtime {key}")
        config = old["case_config"]
        panel = config["panel"]
        profile = "public" if panel == "public" else "eval"
        if config["safety"] != "enforce" or config["max_steps"] != 1200 or config["profile"] != profile:
            raise ValueError(f"{directory}: mismatched rollout settings")
        for line in (directory / "episodes.jsonl").read_text().splitlines():
            row = json.loads(line)
            key = panel, row["task"], row["seed"]
            if (key not in eligible or row["profile"] != profile
                    or row["task"] not in config["tasks"] or row["seed"] not in config["seeds"]):
                raise ValueError(f"{directory}: invalid case {key}")
            if row["status"] == "runtime_error":
                continue
            record = {"row": row, "runtime": old["runtime"], "source": "imported",
                      "run_json_sha256": sha(directory / "run.json")}
            previous = imported.setdefault(key, record)
            if previous["row"] != record["row"] or previous["runtime"] != record["runtime"]:
                raise ValueError(f"Conflicting results for imported case {key}")
    return imported


def verify_resume(original, proposed):
    """Keep an immutable run identity across retry and queue-only launcher changes."""
    if original.keys() != proposed.keys():
        raise ValueError("Run ID already exists with different frozen inputs")
    for key in original:
        if key in {"launcher_sha256", "cases"}:
            continue
        if original[key] != proposed[key]:
            raise ValueError(f"Run ID already exists with different frozen inputs: {key}")
    original_cases = {tuple(case) for case in original["cases"]}
    proposed_cases = {tuple(case) for case in proposed["cases"]}
    if original_cases != proposed_cases or len(original["cases"]) != len(proposed["cases"]):
        raise ValueError("Run ID already exists with a different case bank")


def case_path(output, case):
    panel, task, seed = case
    return output / "episodes" / panel / task / f"{seed}.json"


def import_committed_run(spec, directory):
    """Carry a read-only snapshot across Volumes without replaying committed cases."""
    original = read(directory / "run.json")
    verify_resume(original, spec)
    original_sha = sha(directory / "run.json")
    results = {}
    for entry in spec["cases"]:
        case = tuple(entry)
        path = case_path(directory, case)
        if not path.is_file():
            continue
        record = read(path)
        row = record["row"]
        if ((row["task"], row["seed"]) != case[1:]
                or row["profile"] != ("public" if case[0] == "public" else "eval")
                or any(record["runtime"][key] != value for key, value in spec["engine_identity"].items())):
            raise ValueError(f"Invalid committed row in source Volume snapshot: {case}")
        results[case] = dict(record, carried_over_run_sha256=original_sha)
    return results


def metrics(rows):
    result = summarize(rows)
    result["end_reasons"] = dict(Counter(row["end_reason"] or "unknown" for row in rows))
    result["failure_codes"] = dict(Counter(row["failure_code"] for row in rows if row["failure_code"]))
    result["protective_stop_reasons"] = dict(Counter(
        row["protective_stop"]["limit"] for row in rows if row["protective_stop"]
    ))
    result["cases_with_clamps"] = sum(bool(row.get("clamps")) for row in rows)
    clamps = Counter()
    for row in rows:
        clamps.update(row.get("clamps", {}))
    result["clamp_counts"] = dict(clamps)
    peak_forces = [row.get("safety_peaks", {}).get("tcp_force_n") for row in rows]
    peak_forces = [value for value in peak_forces if value is not None]
    result["tcp_force_above_120n"] = {
        "numerator": sum(value > 120 for value in peak_forces), "denominator": len(peak_forces),
    }
    phases = Counter()
    final_reasons = Counter()
    phase_traces = 0
    stop_reasons = Counter()
    watchdog_steps = []
    for row in rows:
        events = row.get("phase_trace") or []
        if not events or row["steps"] is None:
            continue
        phase_traces += 1
        end = row["steps"]
        events = [{"phase": "before_first_trace", "step": 0}, *events]
        for here, following in zip(events, [*events[1:], {"step": end}]):
            phases[here["phase"]] += max(0, min(end, following["step"]) - min(end, here["step"]))
        stop = row.get("policy_stop") or {}
        if stop.get("reason"):
            stop_reasons[stop["reason"]] += 1
            if "watchdog" in stop["reason"]:
                watchdog_steps.append(stop["step"])
        reason = stop.get("reason") or events[-1].get("reason")
        if not row["success"] and isinstance(reason, str):
            final_reasons[reason] += 1
    result["traced_phase_rollouts"] = phase_traces
    result["phase_physics_steps"] = dict(phases)
    result["policy_stop_reasons"] = dict(stop_reasons)
    result["watchdog_commanded_stop_steps"] = {
        "n": len(watchdog_steps), "mean": round(sum(watchdog_steps) / len(watchdog_steps), 6)
        if watchdog_steps else None,
    }
    result["top_final_trace_reasons_on_failure"] = dict(final_reasons.most_common(3))
    traces = [row["motion_diagnostics"] for row in rows if "motion_diagnostics" in row]
    result["motion_traces"] = len(traces)
    result["no_nonzero_joint_action"] = sum(trace["nonzero_joint_actions"] == 0 for trace in traces)
    return result


def completeness(planned, records, launches):
    cases = {tuple(case) for case in planned}
    missing = cases - records.keys()
    errors = {tuple(item["case"]) for launch in launches
              for item in launch.get("infrastructure_errors", ()) if item["case"] is not None}
    pending = {tuple(case) for launch in launches if "completed" not in launch
               for case in launch.get("queued_cases", ())}
    missing_pending = missing & pending
    missing_infrastructure = (missing & errors) - missing_pending
    return {
        "planned": len(cases), "committed": len(cases & records.keys()), "missing": len(missing),
        "missing_pending": len(missing_pending), "missing_after_infrastructure_failure": len(missing_infrastructure),
        "other_missing_or_not_queued": len(missing - missing_pending - missing_infrastructure),
    }


def summarize_directory(output):
    spec = read(output / "run.json")
    cases = [tuple(case) for case in spec["cases"]]
    records = {case: read(case_path(output, case)) for case in cases if case_path(output, case).is_file()}
    launches = [read(path) for path in sorted((output / "launches").glob("*.json"))]
    panels = {
        "priority_held_out": [case for case in select(cases, spec["splits"], "priority") if case[0] == "coverage"],
        "public": [case for case in cases if case[0] == "public"],
        **{group: [case for case in cases if spec["splits"].get(case[1]) == group]
           for group in ("train", "held_out")},
    }
    results = {}
    for panel, planned in panels.items():
        relevant = [records[case] for case in planned if case in records]
        rows = [record["row"] for record in relevant]
        result = metrics(rows)
        result["scheduled_bank"] = len(planned)
        result["completeness"] = completeness(planned, records, launches)
        result["native_imports"] = sum(record["source"] == "imported" for record in relevant)
        result["runtime_platforms"] = dict(Counter(record["runtime"]["platform"] for record in relevant))
        result["per_task"] = reduce_rows(rows, sorted({case[1] for case in planned}))
        if panel == "public":
            result["quality_gate_cases"] = sum(row["success"] and row["precision"] >= 0.9
                                               and row["steps"] < 400 for row in rows)
        results[panel] = result
    return spec, records, results


def paired(baseline, candidate):
    from .coverage_compare import match_status

    result = {}
    for group in ("train", "held_out", "public"):
        matched = []
        mismatch = Counter()
        for case in baseline.keys() & candidate.keys():
            if group != candidate[case].get("group", case[0]):
                continue
            before, after = baseline[case]["row"], candidate[case]["row"]
            absent, changed = match_status(before, after, entrant=True)
            if absent or changed:
                mismatch.update([*(f"missing:{key}" for key in absent), *changed])
            else:
                matched.append((before, after))
        result[group] = {
            "matched_pairs": len(matched), "unmatched_fields": dict(mismatch),
            "baseline": metrics([pair[0] for pair in matched]),
            "candidate": metrics([pair[1] for pair in matched]),
        }
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--compare", type=Path, help="Baseline directory with matching case journals")
    args = parser.parse_args()
    spec, records, results = summarize_directory(args.output)
    report = {"controller": spec["controller"], "panels": results,
              "launches": [read(path) for path in sorted((args.output / "launches").glob("*.json"))]}
    if spec.get("trained_candidate"):
        report["trained_candidate"] = spec["trained_candidate"]
    if args.compare:
        before_spec, before, _ = summarize_directory(args.compare)
        for key in ("protocol", "manifest_sha256", "coverage_pack_sha256", "engine_identity"):
            if before_spec[key] != spec[key]:
                raise ValueError(f"Cannot pair runs with mismatched {key}")
        if before_spec["harness_sha256"] not in (spec["harness_sha256"], CPU_BASELINE_HARNESS):
            raise ValueError("Cannot pair runs with different observation/action protocol source")
        report["strict_pairs"] = paired(
            before, {case: dict(record, group=spec["splits"].get(case[1], "public"))
                     for case, record in records.items()},
        )
    print(json.dumps(report, indent=2, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
