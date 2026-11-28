"""Reproducible hard-pose diagnostics using the unmodified public practice runner."""
from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
from urllib.request import urlopen

from evaluation import compare as official_compare
from evaluation.run_bank import write_json, weights_digest

ROOT = Path(__file__).resolve().parents[1]
SUITE_PATH = ROOT / "configs/stress_suite.json"
PUBLIC_TASKS = {"bolt_to_tray", "bolt_and_nut_to_fixture"}
ROOMS = {"workshop", "office", "industrial_bay", "real_cell"}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def load_suite(path=SUITE_PATH, *, screen=False):
    suite = json.loads(Path(path).read_text())
    cases = suite["cases"]
    require(suite["id"] == "pressure" and suite["schema_version"] == 1, "unsupported diagnostic suite")
    require(len(cases) == suite["case_count"] == 64, "pressure suite must contain 64 cases")
    require(len({(case["task_id"], case["seed"]) for case in cases}) == 64, "duplicate diagnostic case")
    counts = defaultdict(int)
    for case in cases:
        require(case["task_id"] in PUBLIC_TASKS and case["room"] in ROOMS, "unsupported public task or room")
        require(type(case["seed"]) is int and 2000 <= case["seed"] < 10000, "invalid diagnostic seed")
        counts[(case["task_id"], case["room"])] += 1
    require(len(counts) == 8 and set(counts.values()) == {8}, "each public task and room must have eight cases")
    if screen:
        suite = {**suite, "id": "pressure_screen", "case_count": 4,
                 "cases": [case for case in cases if case["seed"] in suite["pressure_screen"]["seeds"]],
                 "rooms": ["workshop", "office"],
                 "selection": suite["pressure_screen"]["purpose"],
                 "strata": {"standing_bolt": 1, "washer": 1, "fixture_both_hard_poses": 2,
                            "rooms": ["workshop", "office"]}}
        require(len(suite["cases"]) == 4, "pressure screen must contain four predeclared cases")
    return suite


def suite_digest(suite):
    raw = json.dumps(suite, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    return "sha256:" + hashlib.sha256(raw).hexdigest()


def groups_for(cases):
    groups = defaultdict(list)
    for case in cases:
        groups[(case["task_id"], case["room"])].append(case)
    return list(groups.values())


def count_events(value):
    if isinstance(value, dict):
        return sum(count_events(item) for item in value.values())
    require(type(value) is int and value >= 0, "event counters must be non-negative integers")
    return value


def checked_rows(report, cases, *, max_steps=None, safety_stop="measure"):
    require(report.get("scorer") == "engine-v2" and report.get("error") is None,
            "official report must use engine-v2 without an error")
    require(report.get("act_budget_s") == 90.0, "unexpected official report budget")
    expected = {(case["task_id"], case["seed"]): case for case in cases}
    indexed = official_compare.index_episodes(report, set(expected),
                                             {"max_steps": max_steps, "safety_stop": safety_stop})
    result = []
    for key, (row, points) in indexed.items():
        seconds = row.get("act", {}).get("total_s")
        require(type(seconds) in (int, float) and math.isfinite(seconds) and seconds >= 0,
                "invalid act seconds")
        require(row["steps"] <= 1200, "episode exceeds the public 1200-step protocol")
        clamps, held = count_events(row.get("clamps", {})), count_events(row.get("held", {}))
        operational = not row.get("failure_code") and clamps == held == 0 and seconds <= 60.0
        result.append({**row, "diagnostic_case": expected[key], "diagnostic_points": points,
                       "strict_pass": row["success"] and operational})
    return result


def summarize(suite, rows, *, status, modified=False):
    expected = {(case["task_id"], case["seed"]) for case in suite["cases"]}
    actual = {(row["task"], row["seed"]) for row in rows}
    require(len(actual) == len(rows) and actual <= expected, "summary has duplicate or unknown cases")
    by_task = defaultdict(list)
    for row in rows:
        by_task[row["task"]].append(row["diagnostic_points"])
    breakdown = {task: sum(values) / len(values) for task, values in by_task.items()}
    full = actual == expected and not modified
    return {"schema_version": 1, "suite": suite["id"], "suite_sha256": suite_digest(suite),
            "report_kind": "public_diagnostic_summary", "status": status, "expected_cases": suite["case_count"],
            "completed_cases": len(rows), "full_suite": full, "protocol_modified": modified,
            "successes": sum(row["success"] for row in rows),
            "strict_successes": sum(row["strict_pass"] for row in rows),
            "strict_suite_pass": full and all(row["strict_pass"] for row in rows),
            "total": sum(breakdown.values()) / len(breakdown) if breakdown else None,
            "breakdown": breakdown, "episodes": rows, "strict_gates": suite["strict_gates"]}


def command_for(args, cases, weights):
    command = [str(ROOT / "tools/practice_desktop.sh"), str(weights),
               "--policy-revision", args.revision]
    if args.policy_repo:
        command += ["--policy-repo", str(Path(args.policy_repo).resolve())]
    subdir = args.policy_subdir or ("evaluation/challengers/vision_ik" if args.candidate == "vision_ik" else None)
    if subdir:
        command += ["--policy-subdir", subdir]
    command += ["--engine", args.engine, "--tasks", cases[0]["task_id"],
                "--seeds", ",".join(str(case["seed"]) for case in cases),
                "--act-timeout", "10", "--warmup-acts", "3"]
    if args.max_steps is not None:
        command += ["--max-steps", str(args.max_steps)]
    return command


def run_suite(args):
    suite = load_suite(screen=args.screen)
    require(re.fullmatch(r"[0-9a-f]{40}", args.revision), "--revision must be a full policy commit SHA")
    require(re.fullmatch(r"[0-9a-f]{40}", args.engine_revision), "--engine-revision must be a full SHA")
    require(args.case_limit is None or 1 <= args.case_limit <= suite["case_count"], "--case-limit must fit the selected suite")
    require(args.max_steps is None or 1 <= args.max_steps <= 1200, "--max-steps must be between 1 and 1200")
    require(args.candidate != "release" or (args.policy_repo and args.weights),
            "release candidates require --policy-repo and --weights")
    fixture = ROOT / ("evaluation/fixtures/vision_ik_snapshot" if args.candidate == "vision_ik"
                      else ".local/weights/contract-smoke")
    weights = Path(args.weights).resolve() if args.weights else fixture
    require(weights.is_dir() and any(path.is_file() for path in weights.rglob("*")),
            "provide a nonempty local snapshot with --weights")
    with urlopen(args.engine.rstrip("/") + "/readyz", timeout=5) as response:
        ready = json.load(response)
    require(ready.get("ready") is True and ready.get("schema_version") == 3
            and ready.get("scorer") == "engine-v2", "public engine must be ready with schema 3 and engine-v2")
    require(PUBLIC_TASKS <= set(ready.get("tasks", [])), "engine must serve both public tasks")
    require(ready.get("build", {}).get("safety_stop") in ("measure", "enforce"),
            "engine must report its effective safety-stop mode")
    pack = ROOT / ".local/contestant-pack"
    require((pack / "PUBLISHED_FROM").read_text().strip() == suite["pack_revision"],
            "participant pack differs from the audited suite")
    for name, digest in suite["source_sha256"].items():
        require(hashlib.sha256((pack / "engine" / name).read_bytes()).hexdigest() == digest,
                f"audited public source changed: {name}")
    snapshot_hash = weights_digest(sys.executable, pack, weights, dict(os.environ))
    release_path = ROOT / "docs/competition/runtime/release.json"
    release = json.loads(release_path.read_text())
    output = Path(args.output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    selected = suite["cases"][:args.case_limit] if args.case_limit else suite["cases"]
    modified = args.max_steps is not None
    rows = []
    summary = summarize(suite, rows, status="running", modified=modified)
    summary.update(candidate=args.candidate, source_commit=args.revision, engine=args.engine,
                   engine_ready=ready, pack_revision=suite["pack_revision"], requested_cases=len(selected),
                   max_steps=args.max_steps, weights_directory=str(weights), weights_manifest_sha256=snapshot_hash,
                   release_sha256=hashlib.sha256(release_path.read_bytes()).hexdigest(),
                   image_platform_digest=None, engine_revision=args.engine_revision,
                   engine_revision_basis="operator assertion; HTTP readyz omits source revision")
    write_json(output / "suite.json", suite)
    write_json(output / "summary.json", summary)
    try:
        for cases in groups_for(selected):
            group = output / "groups" / (cases[0]["task_id"] + "-" + cases[0]["room"])
            group.mkdir(parents=True)
            command = command_for(args, cases, weights)
            write_json(group / "command.json", {"argv": command, "cases": cases})
            print(f"Running {group.name}, {len(cases)} cases", flush=True)
            with (group / "report.json").open("wb") as stdout, (group / "practice.log").open("wb") as stderr:
                result = subprocess.run(command, cwd=ROOT, stdout=stdout, stderr=stderr, check=False)
            for line in (group / "practice.log").read_text(errors="replace").splitlines():
                if line.startswith("Practice output: "):
                    staging = Path(line.removeprefix("Practice output: ")).resolve()
                    if staging.parent == (ROOT / ".local/runs").resolve():
                        if (staging / "source.json").is_file():
                            shutil.copyfile(staging / "source.json", group / "source.json")
                        write_json(group / "artifacts.json", {"staging": str(staging),
                                   "journals": str(staging / "journals"), "work": str(staging / "work")})
                    break
            require(result.returncode == 0, f"practice exited {result.returncode}; inspect {group}/practice.log")
            report, report_hash = official_compare.read_object(group / "report.json")
            source = json.loads((group / "source.json").read_text())
            provenance = report["provenance"]
            require(provenance["git_sha"] == source["staged_commit"], "official image ran a different staged commit")
            require(source["source_commit"] == args.revision, "source commit differs from the requested candidate")
            require(provenance["image_manifest_digest"] == release["image"]["manifest_digest"]
                    and provenance["image_platform_digest"] in release["image"]["platform_digests"].values(),
                    "official image digest differs from the pinned release")
            require(summary["image_platform_digest"] in (None, provenance["image_platform_digest"]),
                    "policy image platform changed between groups")
            summary["image_platform_digest"] = provenance["image_platform_digest"]
            require(report.get("startup", {}).get("warmup_acts") == 3, "official warmup count differs")
            require(weights_digest(sys.executable, pack, weights, dict(os.environ)) == snapshot_hash,
                    "weights changed during the diagnostic suite")
            write_json(group / "context.json", {"report_sha256": report_hash, "source": source,
                       "weights_manifest_sha256": snapshot_hash, "provenance": provenance,
                       "engine_ready": ready, "engine_revision": args.engine_revision,
                       "suite_sha256": summary["suite_sha256"], "max_steps": args.max_steps})
            rows.extend(checked_rows(report, cases, max_steps=args.max_steps,
                                     safety_stop=ready["build"]["safety_stop"]))
            summary.update(summarize(suite, rows, status="running", modified=modified))
            write_json(output / "summary.json", summary)
        summary.update(summarize(suite, rows, status="complete", modified=modified))
        write_json(output / "summary.json", summary)
        return summary
    except Exception as exc:
        summary.update(status="failed", error=str(exc))
        write_json(output / "summary.json", summary)
        raise


def compare_summaries(baseline, candidate):
    for value in (baseline, candidate):
        require(value.get("full_suite") is True and value.get("status") == "complete",
                "paired diagnostics require two complete, uncapped suites")
    require(baseline["suite_sha256"] == candidate["suite_sha256"], "suite revisions differ")
    for field in ("engine_ready", "engine_revision", "pack_revision", "release_sha256", "image_platform_digest"):
        require(baseline[field] == candidate[field], f"diagnostic contexts differ in {field}")
    keyed = [{(row["task"], row["seed"]): row for row in report["episodes"]}
             for report in (baseline, candidate)]
    before, after = keyed
    require(len(before) == len(after) == baseline["expected_cases"] == candidate["expected_cases"]
            and before.keys() == after.keys(), "paired cases differ")
    return {"suite_sha256": baseline["suite_sha256"], "paired_cases": len(before),
            "baseline_source_commit": baseline["source_commit"], "candidate_source_commit": candidate["source_commit"],
            "score_delta": candidate["total"] - baseline["total"],
            "completion_delta": candidate["successes"] - baseline["successes"],
            "completion_gains": [list(key) for key in before if after[key]["success"] and not before[key]["success"]],
            "completion_losses": [list(key) for key in before if before[key]["success"] and not after[key]["success"]],
            "strict_success_delta": candidate["strict_successes"] - baseline["strict_successes"]}


AUDIT_SCRIPT = '''
import json, sys
import mujoco
from rc_engine.tasks import rooms
from rc_engine.tasks.tabletop import TabletopEnv
cases=json.load(sys.stdin)
spec=mujoco.MjSpec()
added=rooms.add_rooms(spec)
model=spec.compile()
actual=[]
for task in ("bolt_to_tray", "bolt_and_nut_to_fixture"):
    env=TabletopEnv(task)
    env.render=False
    for case in cases:
        if case["task_id"] != task:
            continue
        env._use_variant(env.task_def.variant_index(case["seed"]))
        ep,layout=env._draw_episode(case["seed"], "public")
        actual.append({"task_id":task,"seed":case["seed"],"room":ep.room,"instruction":ep.instruction,
                       "poses":{name:start.pose for name,start in layout.items()},
                       "clutter_count":len(ep.clutter_pose),"fixture_xy_m":[float(ep.fixture.x),float(ep.fixture.y)],
                       "fixture_yaw_rad":float(ep.fixture.yaw)})
print(json.dumps({"rooms_added":added,"compiled_room_geoms":model.ngeom,"cases":actual}))
'''


def audit_suite(container):
    suite = load_suite()
    result = subprocess.run(["docker", "exec", "-i", container, "python", "-c", AUDIT_SCRIPT],
                            input=json.dumps(suite["cases"]), capture_output=True, text=True, check=False)
    require(result.returncode == 0, f"source audit failed: {result.stderr.strip()}")
    audit = json.loads(result.stdout)
    require(set(audit["rooms_added"]) == ROOMS and audit["compiled_room_geoms"] == 60,
            "room assets failed to load or compile")
    require(audit["cases"] == suite["cases"], "public sampled layout differs from the pinned audit")
    return {"suite_sha256": suite_digest(suite), "verified_cases": 64, "rooms_added": audit["rooms_added"],
            "compiled_room_geoms": audit["compiled_room_geoms"], "method": "independent engine process; no HTTP reset"}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    plan = commands.add_parser("plan", help="show the pinned diagnostic cases")
    plan.add_argument("--screen", action="store_true", help="select the predeclared four-case screen")
    audit = commands.add_parser("audit", help="verify public layouts and room assets in a separate engine process")
    audit.add_argument("--engine-container", required=True)
    run = commands.add_parser("run", help="run official image-based practice for the diagnostic suite")
    run.add_argument("--engine", required=True)
    run.add_argument("--engine-revision", default="f864e36a1fd1d948222db176a43043a7e3b8db03",
                     help="assert the immutable source revision of the running engine")
    run.add_argument("--candidate", choices=("hold", "vision_ik", "release"), required=True)
    run.add_argument("--revision", required=True)
    run.add_argument("--weights")
    run.add_argument("--policy-repo")
    run.add_argument("--policy-subdir")
    run.add_argument("--output", required=True)
    run.add_argument("--screen", action="store_true", help="run the separate four-case pressure_screen")
    run.add_argument("--case-limit", type=int, help="diagnostic subset; fails full-suite coverage")
    run.add_argument("--max-steps", type=int, help="diagnostic cap; fails the full-suite protocol")
    compare = commands.add_parser("compare", help="compare two complete diagnostic summaries")
    compare.add_argument("baseline", type=Path)
    compare.add_argument("candidate", type=Path)
    args = parser.parse_args(argv)
    try:
        if args.command == "plan":
            value = load_suite(screen=args.screen)
        elif args.command == "audit":
            value = audit_suite(args.engine_container)
        elif args.command == "compare":
            value = compare_summaries(json.loads(args.baseline.read_text()), json.loads(args.candidate.read_text()))
        else:
            value = run_suite(args)
        print(json.dumps(value, indent=2, allow_nan=False))
        return 0
    except (ValueError, OSError, KeyError, TypeError) as exc:
        print(f"Stress suite failed: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
