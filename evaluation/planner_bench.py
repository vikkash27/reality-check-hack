"""Compare planner outputs on identical offline inputs using only the standard library."""
import argparse
import hashlib
import json
import math
import statistics
import sys
import time
from pathlib import Path

MANIFEST = Path(__file__).resolve().parents[1] / "configs/planner_bench.json"
SKILLS = ("bolt_to_tray", "washer_to_tray", "smaller_bolt_to_hole", "nut_to_pocket")
TASK = (
    "For each case, return the requested high-level placement skills. Use only the skill "
    "names listed below. Use an empty list if the task is ambiguous or unsupported. A "
    "scene_description, when supplied, is a textual observation. Preserve the requested "
    "order when one is given. Return one JSON object with suite_sha256, model, revision "
    "and predictions. Copy suite_sha256 exactly. Each predictions row contains only "
    "case_id, plan (an object containing only skills, an array of skill names), and "
    "optionally latency_ms if actually measured per case. Omit timing for a batched "
    "response. Emit one row for every case, including abstentions."
)


def fingerprint(value):
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    return hashlib.sha256(encoded).hexdigest()


def blind_packet(manifest):
    """Only allowlist contestant-visible fields. Keep scoring labels in the evaluator."""
    cases = [{k: row[k] for k in ("case_id", "instruction", "scene_description") if k in row}
             for row in manifest["cases"]]
    packet = dict(suite=manifest["suite"], task=TASK, skills=list(SKILLS), cases=cases)
    return dict(**packet, suite_sha256=fingerprint(packet))


def loads(text):
    """Reject ambiguous JSON, including duplicate keys that normal json.loads discards."""
    def object_pairs(pairs):
        value = {}
        for key, item in pairs:
            if key in value:
                raise ValueError(f"Duplicate JSON key: {key}")
            value[key] = item
        return value

    def invalid_number(value):
        raise ValueError(f"Non-finite JSON number: {value}")

    return json.loads(text, object_pairs_hook=object_pairs, parse_constant=invalid_number)


def get_packet():
    return blind_packet(loads(MANIFEST.read_text()))


def check_fields(value, required, optional=()):
    if not isinstance(value, dict):
        raise ValueError("Expected a JSON object")
    missing = set(required) - value.keys()
    extra = value.keys() - set(required) - set(optional)
    if missing or extra:
        raise ValueError(f"Unexpected fields: missing={sorted(missing)}, extra={sorted(extra)}")


def validate_skills(skills):
    if not isinstance(skills, list) or any(s not in SKILLS for s in skills):
        raise ValueError(f"skills must be an array using only {list(SKILLS)}")
    if len(skills) != len(set(skills)):
        raise ValueError("Duplicate placement in plan")


def validate_submission(submission, packet):
    check_fields(submission, ("suite_sha256", "model", "revision", "predictions"))
    if submission["suite_sha256"] != packet["suite_sha256"]:
        raise ValueError("Planner was given a different input packet or protocol")
    for key in ("model", "revision"):
        if not isinstance(submission[key], str) or not submission[key].strip():
            raise ValueError(f"Expected a nonempty {key}")
    rows = submission["predictions"]
    if not isinstance(rows, list):
        raise ValueError("predictions must be an array")
    ids = {case["case_id"] for case in packet["cases"]}
    predictions = {}
    for row in rows:
        check_fields(row, ("case_id", "plan"), ("latency_ms",))
        case_id = row["case_id"]
        if not isinstance(case_id, str) or case_id not in ids or case_id in predictions:
            raise ValueError(f"Unrecognised or duplicate case_id: {case_id!r}")
        check_fields(row["plan"], ("skills",))
        validate_skills(row["plan"]["skills"])
        if "latency_ms" in row:
            ms = row["latency_ms"]
            if type(ms) not in (int, float) or not 0 <= ms <= sys.float_info.max:
                raise ValueError(f"{case_id}: latency_ms must be a finite nonnegative number")
        predictions[case_id] = row
    if predictions.keys() != ids:
        raise ValueError(f"Missing cases: {sorted(ids - predictions.keys())}")
    return predictions


def reference_plan(case):
    """A deliberately simple instruction-only reference, independent of case IDs and labels."""
    words = set(case["instruction"].lower().replace(",", "").rstrip(".").split())
    if {"hole", "nut", "pocket"} <= words and words.intersection({"bolt", "bolts"}):
        return ["smaller_bolt_to_hole", "nut_to_pocket"]
    if "tray" in words and "pocket" not in words and "hole" not in words:
        if "washer" in words:
            return ["washer_to_tray"]
        if "bolt" in words:
            return ["bolt_to_tray"]
    return []


def reference_submission(packet):
    rows = []
    for case in packet["cases"]:
        start = time.perf_counter_ns()
        skills = reference_plan(case)
        elapsed = (time.perf_counter_ns() - start) / 1_000_000
        rows.append(dict(case_id=case["case_id"], plan=dict(skills=skills), latency_ms=elapsed))
    return dict(model="local-keyword", revision="v1", suite_sha256=packet["suite_sha256"],
                predictions=rows)


def summarize(rows):
    n = len(rows)
    answered = sum(bool(row["skills"]) for row in rows)
    correct = sum(row["correct"] for row in rows)
    timings = sorted(row["latency_ms"] for row in rows if row["latency_ms"] is not None)
    return dict(total=n, correct=correct, accuracy=correct / n, answered=answered,
                abstained=n - answered, correct_abstentions=sum(
                    row["correct"] and not row["skills"] for row in rows),
                latency_samples=len(timings),
                latency_p50_ms=statistics.median(timings) if timings else None,
                latency_p95_ms=timings[math.ceil(.95 * len(timings)) - 1] if timings else None)


def compare(prediction_files):
    """Score fully paired predictions against the fixed suite and include the local reference."""
    manifest = loads(MANIFEST.read_text())
    packet = blind_packet(manifest)
    groups = sorted({row["group"] for row in manifest["cases"]})
    report = dict(suite=packet["suite"], suite_sha256=packet["suite_sha256"],
                  labels_sha256=fingerprint(manifest),
                  scope="Offline instruction-to-plan accuracy. No simulator episodes or robot actions.",
                  source=manifest["source"], cases=len(packet["cases"]), groups=groups, planners=[])
    identities = set()
    for index, submission in enumerate([reference_submission(packet), *prediction_files]):
        predictions = validate_submission(submission, packet)
        identity = (submission["model"], submission["revision"])
        if identity in identities:
            raise ValueError(f"Duplicate planner model and revision: {identity}")
        identities.add(identity)
        rows = []
        for case in manifest["cases"]:
            prediction = predictions[case["case_id"]]
            skills = prediction["plan"]["skills"]
            rows.append(dict(**case, skills=skills, correct=skills in case["accepted_skills"],
                             latency_ms=prediction.get("latency_ms")))
        summaries = {group: summarize([r for r in rows if r["group"] == group]) for group in groups}
        report["planners"].append(dict(model=identity[0], revision=identity[1], summary=summarize(rows),
                                       groups=summaries, rows=rows, submission_sha256=fingerprint(submission),
                                       timing_source="local perf_counter" if index == 0 else "operator supplied"))
    return report


def save_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x") as file:
        json.dump(value, file, ensure_ascii=False, indent=2, allow_nan=False)
        file.write("\n")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    sub = cli.add_subparsers(dest="mode", required=True)
    export = sub.add_parser("export", help="Write the frozen, answer-free planner request")
    export.add_argument("path", type=Path)
    score = sub.add_parser("compare", help="Compare each planner with the local keyword reference")
    score.add_argument("predictions", nargs="*", type=Path, help="One JSON response per planner")
    score.add_argument("--output", type=Path, help="Save portable JSON with all cases and timings")
    args = cli.parse_args()
    try:
        if args.mode == "export":
            packet = get_packet()
            save_json(args.path, packet)
            print(f"{len(packet['cases'])} cases, suite {packet['suite_sha256']} -> {args.path}")
            return
        report = compare([loads(path.read_text()) for path in args.predictions])
        if args.output:
            save_json(args.output, report)
        print(report["scope"])
        for planner in report["planners"]:
            metrics = planner["summary"]
            print(f"{planner['model']} ({planner['revision']}): {metrics['correct']}/{metrics['total']} correct, "
                  f"{metrics['answered']} nonempty plans, {metrics['abstained']} abstentions, "
                  f"{metrics['latency_samples']} timed cases")
        if args.output:
            print(f"Case-by-case results: {args.output}")
    except (ValueError, OSError) as exc:
        cli.exit(2, f"Planner benchmark: {exc}\n")


if __name__ == "__main__":
    main()
