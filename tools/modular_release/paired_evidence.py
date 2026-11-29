"""Verify E's separately frozen three-seed paired benchmark for human review."""

import hashlib
import json
import math
import re
import subprocess
import sys
from collections import Counter, defaultdict

if __package__:
    from . import sensor_evidence as sensor
else:
    import sensor_evidence as sensor

# SHA-256 of canonical path-to-SHA256 maps from git archive and the public HF snapshot.
BASELINE_SOURCE_DIGEST = "68b665314a2992afa439ae7e5a23c744032319fa726467608a833917d72329d1"
BASELINE_WEIGHT_DIGEST = "b74f25adb8fab93502196f8fa30482f29f3b7417a860cab5a8975cf6efd59ac6"
SUPERSEDED_BANK_SHA256 = "f41341ad31c7dd530fa7b6fae1a63d7a6e06733787af1924e3cb493fd7660217"
FROZEN_BANK_SHA256 = "bab7b5fd146ea4a50f03cdc6cba4346db8800bd5a518b4e061fd02d8986c49d6"
BASELINE = "753637115dd28c9a50d810723d1a7d83cf37e991"
BASELINE_HF = "3aa6a607cc642162ffb4c6c0946070bb4abf1fed"


def validate_bank(bank_path, manifest_path, motion_path, pack_revision):
    bank = sensor.read(bank_path)
    require = sensor.require
    require(
        bank["schema"] == "modular-fixed-paired-benchmark-v1"
        and bank.get("supersedes_unused_manifest_sha256") == SUPERSEDED_BANK_SHA256
        and bank["baseline_revision"] == BASELINE
        and bank["baseline_hf_snapshot"] == BASELINE_HF
        and bank["pack_published_from"] == pack_revision
        and bank["coverage_manifest_sha256"] == sensor.sha(manifest_path)
        and bank["runner_motion_sha256"] == sensor.sha(motion_path)
        and bank["safety"] == "enforce"
        and bank["max_steps"] == 1200
        and bank["repeats_per_case_group"] == 3
        and bank["panel_weights"] == {"public": 0.25, "authored_held_out": 0.75},
        "Fixed paired bank differs from the expected reference, runtime or protocol",
    )
    task_splits = sensor.read(manifest_path)["tasks"]
    held = {task["task_id"] for task in task_splits if task["v1_split"] == "held_out"}
    public = {task for task, _ in sensor.PUBLIC}
    groups = defaultdict(list)
    ids = set()
    seeds = set()
    for case in bank["cases"]:
        panel, task, seed = case["panel"], case["task"], case["seed"]
        require(
            (panel == "public" and case["profile"] == "public" and task in public)
            or (panel == "authored_held_out" and case["profile"] == "eval" and task in held),
            "Unexpected case in fixed paired bank",
        )
        require(
            case["case_id"] not in ids
            and (panel, task, seed) not in seeds
            and type(seed) is int
            and type(case["repeat"]) is int,
            "Duplicate case or nondeterministic seed in fixed paired bank",
        )
        ids.add(case["case_id"])
        seeds.add((panel, task, seed))
        groups[(panel, task, case["case_group"])].append(case)
    for cases in groups.values():
        require(
            len(cases) == 3 and {case["repeat"] for case in cases} == {0, 1, 2},
            "Fixed paired bank requires three different seeds in every case group",
        )
    anchors = {(row["task"], row["seed"]) for row in bank["cases"] if row["panel"] == "public" and row["repeat"] == 0}
    require(anchors == sensor.PUBLIC, "Fixed benchmark is missing an original public anchor")
    for (panel, task, _), cases in groups.items():
        if panel == "public" and task == "bolt_to_tray":
            require(
                len({case["seed"] % 2 for case in cases}) == 1,
                "Tray repeats must preserve the anchor's even-bolt or odd-washer variant",
            )
    public_groups = Counter(task for panel, task, _ in groups if panel == "public")
    held_groups = sum(panel == "authored_held_out" for panel, _, _ in groups)
    require(
        public_groups == {task: 4 for task in public}
        and held_groups >= 20
        and len(ids) == bank["arm_case_count"] == len(groups) * 3,
        "Incomplete fixed paired case grid",
    )
    return bank


def check_rows(directory, bank):
    """Check scorer units and presence of measured values on every attempt."""
    hashes = {}
    for case in bank["cases"]:
        path = directory / f"{case['case_id']}.json"
        row = sensor.read(path)
        sensor.require(all(row[key] == value for key, value in case.items()), "Paired rollout identity mismatch")
        sensor.require(
            type(row["success"]) is bool
            and type(row["steps"]) is int
            and 0 < row["steps"] <= 1200
            and row["status"] == ("success" if row["success"] else "failed")
            and row["end_reason"] in (("done",) if row["success"] else ("protective_stop", "step_limit"))
            and not row.get("failure_code")
            and (row["end_reason"] == "protective_stop") == (row["protective_stop"] is not None),
            "Incomplete or inconsistent paired rollout",
        )
        sensor.episode_points(row)
        values = [row["wall_seconds"], row["act_seconds"], row["safety_peaks"]["tcp_force_n"]]
        sensor.require(
            all(type(value) in (int, float) and math.isfinite(value) and value >= 0 for value in values),
            "Missing elapsed time or peak force in paired rollout",
        )
        sensor.require(
            set(row["reset_view_sha256"]) == sensor.VIEWS
            and all(
                re.fullmatch("[0-9a-f]{64}", value)
                for value in [row["initial_state_sha256"], *row["reset_view_sha256"].values()]
            )
            and row["room"]
            and row["instruction"]
            and row["target_parts"],
            "Missing paired reset evidence",
        )
        hashes[case["case_id"]] = sensor.sha(path)
    return hashes


def map_digest(values):
    return hashlib.sha256(json.dumps(values, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def verify_arm(directory, arm, bank, bank_sha, harness_files, sdk_hashes, receipt_path, source_hashes, weight_hashes):
    run = sensor.read(directory / "run.json")
    sensor.require(
        run["schema"] == "modular-fixed-paired-benchmark-run-v1"
        and run["arm"] == arm
        and run["manifest_sha256"] == bank_sha
        and run["safety"] == bank["safety"]
        and run["harness_sha256"] == harness_files,
        "Fixed paired run identity mismatch",
    )
    source, controller = run["source"], run["controller_identity"]
    sensor.require(
        controller["kind"] == "observation_only_policy"
        and controller["revision"] == source["revision"]
        and controller["files_sha256"] == source["source_sha256"]
        and controller["weight_sha256"] == source["weights_sha256"]
        and controller["sdk_sha256"] == sdk_hashes,
        "Paired controller or SDK identity mismatch",
    )
    if arm == "baseline":
        sensor.require(
            source["revision"] == BASELINE
            and source["weight_revision"] == BASELINE_HF
            and map_digest(source["source_sha256"]) == BASELINE_SOURCE_DIGEST
            and map_digest(source["weights_sha256"]) == BASELINE_WEIGHT_DIGEST,
            "Paired reference differs from the deployed 7536371 source or five-file HF snapshot",
        )
    else:
        sensor.require(
            source["revision"] == sensor.read(receipt_path)["challenger_revision"]
            and source["source_sha256"] == source_hashes
            and source["weights_sha256"] == weight_hashes
            and ("receipt_sha256" not in source or source["receipt_sha256"] == sensor.sha(receipt_path)),
            "Paired entrant differs from the exact eligible release capsule",
        )
    return check_rows(directory, bank)


def verify(args, manifest_path, pack_revision, source_hashes, weight_hashes):
    bank_sha = sensor.sha(args.paired_bank)
    sensor.require(bank_sha == FROZEN_BANK_SHA256, "Fixed paired bank differs from E's preregistered digest")
    bank = validate_bank(args.paired_bank, manifest_path, args.pack / "runner/rc_runner/motion.py", pack_revision)
    harness = (args.paired_harness_dir or args.harness_dir).resolve()
    harness_files = {
        name: sensor.sha(harness / name)
        for name in ("fixed_paired_benchmark.py", "coverage.py", "coverage_policy.py", "sensor_release_gate.py")
    }
    sdk = args.pack / "starter/rc_sdk/rc_sdk"
    sdk_hashes = {p.relative_to(sdk).as_posix(): sensor.sha(p) for p in sdk.rglob("*.py")}
    sensor.require(sdk_hashes, "Missing pinned organiser SDK")
    row_hashes = {}
    for arm, directory in (("baseline", args.paired_baseline), ("candidate", args.paired_candidate)):
        row_hashes[arm] = verify_arm(
            directory, arm, bank, bank_sha, harness_files, sdk_hashes, args.source_receipt, source_hashes, weight_hashes
        )
    out = args.out / "paired-comparison.json"
    # E's compare subcommand reads completed rows only. It never runs policy rollouts.
    subprocess.run(
        [
            sys.executable,
            "-B",
            "-m",
            "evaluation.modular_skills.fixed_paired_benchmark",
            "--manifest",
            str(args.paired_bank.resolve()),
            "--manifest-sha256",
            bank_sha,
            "compare",
            "--baseline",
            str(args.paired_baseline.resolve()),
            "--candidate",
            str(args.paired_candidate.resolve()),
            "--out",
            str(out),
        ],
        cwd=harness.parents[1],
        check=True,
    )
    result = sensor.read(out)
    sensor.require(result == sensor.read(args.paired_report), "E comparison differs from the recomputed paired report")
    check_comparison(result, bank, bank_sha)
    return {
        "manifest_sha256": bank_sha,
        "comparison_sha256": sensor.sha(out),
        "row_sha256": row_hashes,
        "strict_pairs": result["strict_pairs"],
        "arms": result["arms"],
        "paired_score_delta": result["paired_score_delta"],
        "uncertainty": result["uncertainty"],
        "paired_delta_interval": result["paired_delta_interval"],
        "decision": "human review of improvement and uncertainty; Vikkash's explicit go is required",
    }


def check_comparison(result, bank, bank_sha):
    sensor.require(
        result["schema"] == "modular-fixed-paired-benchmark-comparison-v1"
        and result["manifest_sha256"] == bank_sha
        and result["strict_pairs"] == bank["arm_case_count"]
        and result["uncertainty"] == bank["uncertainty"],
        "Incomplete fixed paired comparison",
    )
    ci = result["paired_delta_interval"]
    sensor.require(
        len(ci) == 2 and all(math.isfinite(x) for x in ci) and ci[0] <= ci[1], "Missing paired uncertainty interval"
    )
    entrant = result["arms"]["candidate"]["panels"]
    sensor.require(
        all(panel["protective_stops"] == 0 for panel in entrant.values())
        and entrant["authored_held_out"]["success_over_attempted"]["numerator"] > 0
        and result["paired_score_delta"] > 0,
        "Paired benchmark failed improvement, held-out or safety gate",
    )
