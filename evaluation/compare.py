"""Compare two saved official practice reports on a configured public seed bank."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BANKS = ("quick", "promotion", "final_untouched")
POLICY_FAILURES = ("policy_crashed", "policy_timeout", "policy_http_error", "policy_protocol_violation")
END_REASONS = (None, "step_limit", "act_budget_exceeded", "protective_stop")
MATCH = ("execution_mode", "engine_revision", "hardware", "platform", "settings")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def unique_fields(pairs):
    obj = {}
    for key, value in pairs:
        require(key not in obj, f"duplicate JSON field {key}")
        obj[key] = value
    return obj


def read_object(path):
    raw = path.read_bytes()
    obj = json.loads(raw, object_pairs_hook=unique_fields, parse_constant=reject_constant)
    require(isinstance(obj, dict), f"{path} must hold one JSON object")
    return obj, hashlib.sha256(raw).hexdigest()


def reject_constant(value):
    raise ValueError(f"non-finite JSON number {value}")


def nonempty_string(value):
    return isinstance(value, str) and bool(value.strip())


def nonnegative_number(value):
    return type(value) in (int, float) and math.isfinite(value) and value >= 0


def revision(value, field, pattern):
    require(isinstance(value, str) and re.fullmatch(pattern, value), f"invalid {field}")


def public_cases(config, bank):
    tasks, seeds = config["public_tasks"], config[bank]["seeds"]
    require(isinstance(tasks, list) and tasks and all(map(nonempty_string, tasks)), "invalid public tasks")
    require(isinstance(seeds, list) and seeds and all(type(s) is int and s >= 0 for s in seeds),
            "invalid seeds")
    cases = {(task, seed) for task in tasks for seed in seeds}
    require(len(cases) == len(tasks) * len(seeds) == config[bank]["episodes"],
            f"duplicate or incorrect number of {bank} cases")
    return cases


def validate_context(report, context, bank, config, pack, release, release_hash):
    require(context["bank"] == bank, "context bank differs from requested bank")
    require(context["pack_revision"] == pack["published_from"], "participant pack revision differs")
    require(context["release_sha256"] == release_hash, "release SHA256 differs")
    revision(context["engine_revision"], "engine_revision", "[0-9a-f]{40}")
    revision(context["git_sha"], "git_sha", "[0-9a-f]{40}")
    require(nonempty_string(context["hardware"]) and nonempty_string(context["platform"]), "hardware and platform required")

    settings = context["settings"]
    require(isinstance(settings, dict) and settings["judged"] is True, "judged settings required")
    require(settings["scenario_seconds"] == config["local_act_budget_seconds"], "effective /act budget differs")
    require(report["act_budget_s"] == config["documented_act_budget_seconds"], "pack /act budget differs")
    require(settings["camera_configuration"] == "three_view", "invalid camera configuration")
    require(settings["room"] is None or nonempty_string(settings["room"]), "invalid room")
    require(settings["safety_stop"] in ("measure", "enforce"), "invalid safety_stop")
    require(nonnegative_number(settings["act_timeout"]) and settings["act_timeout"] > 0, "invalid act_timeout")
    cap = settings["max_steps"]
    require(cap is None or (type(cap) is int and cap > 0), "invalid max_steps")
    warmup = report["startup"]
    require(type(settings["warmup_acts"]) is int and settings["warmup_acts"] >= 0 and
            isinstance(warmup, dict) and type(warmup["warmup_acts"]) is int and
            warmup["warmup_acts"] == settings["warmup_acts"], "warmup count differs")

    weights = context.get("weights_manifest_sha256")
    if weights is not None:
        revision(weights, "weights_manifest_sha256", "sha256:[0-9a-f]{64}")
    if context["execution_mode"] == "native":
        require("provenance" not in report and "label" not in report, "native report contains image provenance")
        revision(context["runtime_revision"], "runtime_revision", "sha256:[0-9a-f]{64}")
        require(weights is not None, "native weights manifest digest required")
        return

    require(context["execution_mode"] == "official-image", "unsupported execution_mode")
    require(settings["room"] is None, "published image launcher does not accept a room override")
    prov = report["provenance"]
    require(isinstance(prov, dict) and prov["git_sha"] == context["git_sha"], "image git_sha differs")
    revision(prov["tree_sha256"], "provenance.tree_sha256", "sha256:[0-9a-f]{64}")
    image = release["image"]
    require(prov["image_manifest_digest"] == image["manifest_digest"], "image manifest differs")
    require(context["platform"] in image["platform_digests"] and
            prov["image_platform_digest"] == image["platform_digests"][context["platform"]],
            "platform image differs")
    repo, sha, local = prov["hf_repo"], prov["hf_sha"], prov["weights_dir"]
    if repo is not None or sha is not None:
        require(nonempty_string(repo), "invalid hf_repo")
        revision(sha, "hf_sha", "[0-9a-f]{40}")
    if local is not None:
        require(nonempty_string(local) and weights is not None, "local weights manifest digest required")
    else:
        require(repo is not None, "missing model provenance")


def index_episodes(report, expected, settings):
    require(isinstance(report["episodes"], list), "episodes must be a list")
    indexed = {}
    scores = {}
    for row in report["episodes"]:
        require(isinstance(row, dict) and nonempty_string(row["task"]) and type(row["seed"]) is int,
                "invalid episode task/seed")
        key = (row["task"], row["seed"])
        require(key not in indexed, f"duplicate task/seed {key}")
        require(type(row["success"]) is bool and type(row["steps"]) is int and row["steps"] >= 0,
                f"invalid success or steps for {key}")
        require(settings["max_steps"] is None or row["steps"] <= settings["max_steps"], f"step cap exceeded for {key}")
        reason, failure, score = row["end_reason"], row["failure_code"], row["score"]
        require(reason in END_REASONS, f"unknown end_reason {reason} for {key}")
        if failure is not None:
            require(failure in POLICY_FAILURES, f"unscored failure {failure} for {key}")
            require(reason is None and not row["success"], f"contradictory failure for {key}")
            if score is None:
                score = 0.0
        require(nonnegative_number(score), f"invalid or missing engine score for {key}")
        require(reason != "protective_stop" or (settings["safety_stop"] == "enforce" and not row["success"]),
                f"protective stop inconsistent with engine settings for {key}")
        indexed[key] = (row, score)
        scores.setdefault(key[0], []).append(score)
    require(expected == indexed.keys(),
            f"case coverage mismatch: missing={sorted(expected - indexed.keys())}, extra={sorted(indexed.keys() - expected)}")
    means = {task: round(sum(values) / len(values), 6) for task, values in scores.items()}
    actual = report["breakdown"]
    require(isinstance(actual, dict) and actual.keys() == means.keys() and all(
        nonnegative_number(actual[t]) and math.isclose(actual[t], means[t], rel_tol=0, abs_tol=0.000001) for t in means),
        "task breakdown disagrees with episode scores")
    total = round(sum(actual.values()) / len(actual), 6)
    require(nonnegative_number(report["total"]) and math.isclose(report["total"], total, rel_tol=0, abs_tol=0.000001),
            "total disagrees with breakdown")
    return indexed


def load_run(directory, bank, config, expected, pack, release, release_hash):
    try:
        report, digest = read_object(directory / "report.json")
        context, _ = read_object(directory / "context.json")
        require(context["report_sha256"] == digest, "report SHA256 differs from context")
        require(report.get("error") is None, f"practice failed: {report.get('error')}")
        require(report["scorer"] == "engine-v2", "report has no valid engine-v2 score")
        validate_context(report, context, bank, config, pack, release, release_hash)
        rows = index_episodes(report, expected, context["settings"])
        metadata = {"context": context, "provenance": report.get("provenance"),
                    "total": report["total"], "startup": report["startup"]}
        return metadata, rows
    except (KeyError, ValueError, TypeError, OverflowError) as exc:
        raise ValueError(f"{directory}: {exc}") from exc


def compare(baseline, candidate, bank):
    config, config_hash = read_object(ROOT / "configs/evaluation.json")
    pack, _ = read_object(ROOT / "configs/participant_pack.json")
    release, release_hash = read_object(ROOT / "docs/competition/runtime/release.json")
    expected = public_cases(config, bank)
    old, before = load_run(baseline, bank, config, expected, pack, release, release_hash)
    new, after = load_run(candidate, bank, config, expected, pack, release, release_hash)
    for field in MATCH:
        require(old["context"][field] == new["context"][field], f"run contexts differ in {field}")
    if old["context"]["execution_mode"] == "native":
        require(old["context"]["runtime_revision"] == new["context"]["runtime_revision"], "native runtimes differ")
    pairs = []
    for key in sorted(expected):
        old_row, old_score = before[key]
        new_row, new_score = after[key]
        pairs.append({"task": key[0], "seed": key[1], "baseline": old_row, "candidate": new_row,
                      "baseline_points": old_score, "candidate_points": new_score, "delta": new_score - old_score})
    settings = old["context"]["settings"]
    diagnostic = settings["max_steps"] is not None or settings["room"] is not None or settings["safety_stop"] == "enforce"
    return {"bank": bank, "evaluation_config_sha256": config_hash, "paired_cases": len(pairs),
            "scope": "modified public scenarios" if diagnostic else "standard public scenarios",
            "baseline": old, "candidate": new,
            "official_total_delta": new["total"] - old["total"],
            "per_task_mean_delta": {task: statistics.mean(p["delta"] for p in pairs if p["task"] == task)
                                    for task in config["public_tasks"]},
            "completion_gains": sum(p["candidate"]["success"] and not p["baseline"]["success"] for p in pairs),
            "completion_losses": sum(p["baseline"]["success"] and not p["candidate"]["success"] for p in pairs),
            "policy_failures": {side: sum(p[side]["failure_code"] is not None for p in pairs)
                                for side in ("baseline", "candidate")},
            "pairs": pairs}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bank", choices=BANKS, required=True)
    parser.add_argument("baseline", type=Path, help="directory containing report.json and context.json")
    parser.add_argument("candidate", type=Path, help="directory containing report.json and context.json")
    args = parser.parse_args()
    try:
        print(json.dumps(compare(args.baseline, args.candidate, args.bank), indent=2, allow_nan=False))
    except (OSError, ValueError) as exc:
        parser.exit(2, f"comparison rejected: {exc}\n")


if __name__ == "__main__":
    main()
