"""Check completed E sensor-gate artifacts against independent release inputs."""

import hashlib
import json
import math
import re
from collections import defaultdict
from decimal import ROUND_HALF_UP, Decimal

BEST_OFFICIAL_POINTS = 17.03
SENSOR_MODE = "isolated observation-only policy transport and actual RGB"
PUBLIC = {(task, seed) for task in ("bolt_to_tray", "bolt_and_nut_to_fixture") for seed in range(900000, 900004)}
VIEWS = {f"{group}.{role}" for group in ("images", "goal") for role in ("left", "right", "wrist")}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def episode_points(row):
    """Only fully scored, safety-clean rollouts reach the sensor release gate."""
    raw = row["score"]
    require(
        type(raw) in (int, float) and math.isfinite(raw) and raw >= 0, "Missing or invalid engine-v2 episode points"
    )
    if row["success"]:
        quality = row["precision"]
        require(
            type(quality) in (int, float) and math.isfinite(quality) and 0 <= quality <= 1,
            "Missing or invalid success precision",
        )
        expected = 70 + quality * (5 + 10 * math.log2(1200 / row["steps"]))
        require(
            math.isclose(raw, expected, rel_tol=0, abs_tol=1e-6),
            "Completion points disagree with organiser precision and step formula",
        )
    else:
        require(raw < 15, "Incomplete episode points must be below 15")
    return raw


def estimate_points(public, held_out):
    """Substitute the mean authored task score for the unobserved hidden-task mean."""
    require(
        set(public) == {task for task, _ in PUBLIC} and all(len(v) == 4 for v in public.values()),
        "Expected four repetitions of each public task",
    )
    require(
        len(held_out) == 20 and all(len(v) == 1 for v in held_out.values()),
        "Expected one scored repetition of each of 20 authored proxy tasks",
    )
    # rc_runner.scoring rounds each task mean and then the contest total to six decimals.
    public_means = {task: round(sum(values) / len(values), 6) for task, values in public.items()}
    proxy_mean = sum(round(values[0], 6) for values in held_out.values()) / len(held_out)
    points = round((sum(public_means.values()) + 6 * proxy_mean) / 8, 6)
    displayed = float(Decimal(str(points)).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP))
    return {
        "scorer": "engine-v2",
        "kind": "authored_held_out_proxy",
        "public_task_means": public_means,
        "public_tasks": 2,
        "public_repetitions_per_task": 4,
        "held_out_proxy_mean": proxy_mean,
        "proxy_tasks": 20,
        "proxy_repetitions_per_task": 1,
        "public_weight_per_task": 1,
        "official_hidden_tasks": 4,
        "official_hidden_weight_per_task": 1.5,
        "contest_weight_sum": 8,
        "estimated_points": points,
        "leaderboard_precision_points": displayed,
        "must_exceed": BEST_OFFICIAL_POINTS,
        "beats_best": displayed > BEST_OFFICIAL_POINTS,
    }


def validate(
    directory,
    bank_path,
    pin_path,
    harness_dir,
    manifest_path,
    motion_path,
    receipt_path,
    source_hashes,
    weight_hashes,
    provider,
):
    bank, run, summary = (read(path) for path in (bank_path, directory / "run.json", directory / "summary.json"))
    bank_sha = sha(bank_path)
    require(
        bank["schema"] == "modular-sensor-release-gate-v1"
        and run["release_bank_sha256"] == bank_sha
        and bank["mode"] == run["mode"] == SENSOR_MODE,
        "Sensor release bank or observation mode mismatch",
    )
    require(
        bank["coverage_manifest_sha256"] == sha(manifest_path)
        and bank["runner_motion_sha256"] == sha(motion_path)
        and run["harness_sha256"]
        == {name: sha(harness_dir / name) for name in ("coverage.py", "sensor_release_gate.py")},
        "Sensor evidence used different coverage, motion or harness files",
    )
    require(
        bank["max_steps"] == run["max_steps"] == 1200 and run["safety"] == "enforce",
        "Sensor gate requires enforced safety and the complete rollout cap",
    )
    require(bank["held_out_only_seed"] not in bank["earlier_confirmation_seeds"], "Reused confirmation seed")
    held = {task["task_id"] for task in read(manifest_path)["tasks"] if task["v1_split"] == "held_out"}
    expected = {("public", task, seed, "public") for task, seed in PUBLIC}
    expected.update(("held_out", task, bank["held_out_only_seed"], "eval") for task in held)
    bank_cases = [tuple(row[k] for k in ("panel", "task", "seed", "profile")) for row in bank["cases"]]
    require(
        len(held) == 20
        and len(bank_cases) == len(run["cases"]) == len(expected)
        and expected == set(bank_cases) == {tuple(case) for case in run["cases"]},
        "Incomplete, repeated or foreign sensor cases",
    )
    require(
        run["stage"] in ("full", "held-out")
        and summary["stage"] == run["stage"]
        and summary["complete"] == summary["release_bank_cases"] == 28,
        "Incomplete sensor evidence",
    )
    if pin_path:
        pin = read(pin_path)
        require(
            pin["schema"] == "modular-sensor-candidate-pin-v1"
            and pin["release_bank_sha256"] == bank_sha
            and pin["candidate"] == run["candidate"]
            and run["candidate_pin_sha256"] == sha(pin_path),
            "Sensor candidate pin mismatch",
        )
        candidate = pin["source"]
    else:
        require(run["candidate_pin_sha256"] is None, "Supply E's independently recorded candidate pin")
        candidate = bank["candidates"][run["candidate"]]
    receipt = read(receipt_path)
    require(
        run["source"] == candidate
        and candidate["source_sha256"] == source_hashes
        and candidate["weights_sha256"] == weight_hashes
        and candidate["revision"] == receipt["challenger_revision"],
        "Sensor evidence source or weights differ from the packaged capsule",
    )
    if "receipt_sha256" in candidate:
        require(candidate["receipt_sha256"] == sha(receipt_path), "Sensor capsule receipt hash mismatch")
    if provider == "optical":
        require(candidate["sensor"] == "optical_rgb_only", "Unexpected optical sensor identity")

    counts = {"public": 0, "held_out": 0}
    scores = {"public": defaultdict(list), "held_out": defaultdict(list)}
    row_hashes = {}
    for panel, task, seed, profile in sorted(expected):
        file = directory / f"{panel}-{task}-{seed}.json"
        row = read(file)
        require(
            tuple(row[k] for k in ("panel", "task", "seed", "profile")) == (panel, task, seed, profile),
            "Sensor rollout identity mismatch",
        )
        require(
            type(row["success"]) is bool
            and row["status"] == ("success" if row["success"] else "failed")
            and row["end_reason"] == ("done" if row["success"] else "step_limit")
            and row["protective_stop"] is None
            and row["failure_code"] is None,
            "Sensor rollout stopped or failed to execute",
        )
        require(
            type(row["steps"]) is int
            and 0 < row["steps"] <= 1200
            and set(row["reset_view_sha256"]) == VIEWS
            and all(
                re.fullmatch("[0-9a-f]{64}", value)
                for value in [row["initial_state_sha256"], *row["reset_view_sha256"].values()]
            ),
            "Missing simulation or six-view reset evidence",
        )
        scores[panel][task].append(episode_points(row))
        counts[panel] += row["success"]
        row_hashes[file.name] = sha(file)
    estimate = estimate_points(scores["public"], scores["held_out"])
    require(
        counts["public"] >= 6 and counts["held_out"] >= 4 and estimate["beats_best"],
        f"Sensor gate failed: {counts}, authored-proxy estimate {estimate['leaderboard_precision_points']:.2f}"
        f" (must exceed {BEST_OFFICIAL_POINTS:.2f})",
    )
    require(summary["passed"] is True and summary["public_admission"] is True, "E summary did not pass")
    for panel, size in (("public", 8), ("held_out", 20)):
        metrics = summary["panels"][panel]
        require(
            metrics["protective_stops"] == 0
            and metrics["success_over_attempted"] == {"numerator": counts[panel], "denominator": size},
            "E summary disagrees with rollout records",
        )
    return {
        "successes": counts,
        "score_estimate": estimate,
        "attempts": {"public": 8, "held_out": 20},
        "protective_stops": 0,
        "bank_sha256": bank_sha,
        "run_sha256": sha(directory / "run.json"),
        "summary_sha256": sha(directory / "summary.json"),
        "case_sha256": row_hashes,
    }
