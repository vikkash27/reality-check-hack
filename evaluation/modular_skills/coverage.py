"""Closed-loop evaluation of the 71 authored tasks on matched reserved seeds."""
from __future__ import annotations

import argparse
import base64
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import importlib
import json
import multiprocessing
import os
from pathlib import Path
import statistics
import subprocess
import sys
import time
import traceback

from .coverage_policy import PolicyProcess

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_SEEDS = tuple(range(900000, 900008))
PUBLIC_TASKS = ("bolt_to_tray", "bolt_and_nut_to_fixture")
PUBLIC_SEEDS = DEFAULT_SEEDS[:4]
ROLES = ("wrist", "left", "right")
PROPRIO = ("joint_pos", "joint_vel", "gripper", "ee_pos", "ee_quat")
STATUSES = ("success", "failed", "unsupported", "runtime_error")
JPEG_QUALITY = 90

_CONTEXT = None


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def file_hashes(root, pattern="*"):
    return {p.relative_to(root).as_posix(): sha(p)
            for p in sorted(root.rglob(pattern)) if p.is_file()
            and not {".git", "__pycache__"}.intersection(p.relative_to(root).parts)}


def object_hash(value):
    return hashlib.sha256(json.dumps(value, allow_nan=False, sort_keys=True).encode()).hexdigest()


def revision(root):
    return subprocess.check_output(["git", "-C", str(root), "rev-parse", "HEAD"],
                                   text=True).strip()


def verify_pack(path, bundle):
    identity = json.loads((bundle / "manifest.json").read_text())["participant_pack"]
    published = (path.parent / "PUBLISHED_FROM").read_text().strip()
    if published != identity["published_from"]:
        raise ValueError(f"Wrong organiser pack revision {published}")
    for name, expected in identity["reference_files"].items():
        if sha(path.parent / name) != expected:
            raise ValueError(f"Wrong organiser pack reference file {name}")
    validated = json.loads((bundle / "validation_native.json").read_text())["engine_files_sha256"]
    for name, expected in validated.items():
        if sha(path / name) != expected:
            raise ValueError(f"Wrong validated engine file {name}")


def policy_packet(wire, public=False):
    """Construct the complete entrant message with an anonymous case identifier."""
    packet = {
        "schema_version": wire["schema_version"],
        "episode_id": "coverage-episode",
        "step": wire["step"],
        "instruction": wire["instruction"],
        "images": {role: wire["images"][role] for role in ROLES},
        "goal": {role: wire["goal"][role] for role in ROLES},
        "proprio": {name: wire["proprio"][name] for name in PROPRIO},
    }
    if public:
        packet["task_id"] = wire["task_id"]
    return packet


def init_worker(options):
    global _CONTEXT
    # The frozen expert source takes priority only inside an offline physics worker.
    if options.expert:
        sys.path.insert(0, str(options.expert_source))
    from data_pipeline.sim import engine

    eng = engine.load(options.engine)
    from rc_engine.packs import load_packs
    from rc_engine.tasks import Catalog, builtin_catalog

    if options.panel == "public":
        catalog = builtin_catalog()
    else:
        catalog = Catalog()
        load_packs(options.bundle / "packs/coverage", catalog)
    sys.path.insert(0, str(options.engine.parent / "runner"))
    from rc_runner import motion
    expert_type = unsupported = None
    if options.expert:
        module, name = options.expert.split(":", 1)
        expert_type = getattr(importlib.import_module(module), name)
        from data_pipeline.sim.teacher import UnsupportedScene
        unsupported = UnsupportedScene
    _CONTEXT = options, eng, catalog, expert_type, unsupported, motion


def case_row(task, seed, profile):
    return dict(task=task, seed=seed, profile=profile, status="runtime_error", success=False,
                supported=None, steps=None, score=None, precision=None, quality_limit=None,
                protective_stop=None, end_reason=None, failure_code=None)


def run_case(case):
    options, eng, catalog, expert_type, unsupported, motion = _CONTEXT
    task, seed = case
    report = case_row(task, seed, options.profile)
    start = time.monotonic()
    env = entrant = result = None
    calls = 0
    act_seconds = 0.0
    phase = None
    stage = "reset"
    clamps, holds = {}, {}
    trace_actions = getattr(options, "trace_actions", False)
    nonzero_actions = gripper_changes = 0
    first_nonzero_step = last_nonzero_step = None
    try:
        env = catalog.make(task)
        env.configure_episode("three_view", options.cap, None)
        env.render = not options.expert
        observation = env.reset(seed, options={"profile": options.profile})
        report.update(room=env.episode.room, instruction=env.spec.sentence(), steps=0,
                      initial_state_sha256=env.state_hash())
        report["target_parts"] = [env.task.part(goal.part).part.part_id for goal in env.task.goals]
        grip = float(observation.gripper)
        first_packet = None
        if options.policy:
            stage = "encode_observation"
            wire = eng.schema.encode_obs(env.spec, 0, observation, JPEG_QUALITY)
            first_packet = policy_packet(wire, public=options.panel == "public")
            report["reset_view_sha256"] = {
                f"{key}.{role}": hashlib.sha256(base64.b64decode(first_packet[key][role])).hexdigest()
                for key in ("images", "goal") for role in ROLES
            }
        stage = "controller_load"
        load_start = time.monotonic()
        if expert_type:
            expert = expert_type(env, eng.mujoco)
        else:
            entrant = PolicyProcess(options.policy, options.weights, options.entry_point,
                                    options.sdk_path, options.policy_python, trace=trace_actions)
            report["policy_runtime"] = entrant.runtime
        report.update(supported=True, load_seconds=round(time.monotonic() - load_start, 6))
        while True:
            stage = "encode_observation"
            step = env.step_count
            if entrant:
                if step == 0:
                    packet = first_packet
                else:
                    wire = eng.schema.encode_obs(env.spec, step, observation, JPEG_QUALITY)
                    packet = policy_packet(wire, public=options.panel == "public")
            stage = "act"
            call_start = time.monotonic()
            calls += 1
            try:
                if entrant:
                    response = entrant.act(packet, max(0.001, 90.0 - act_seconds))
                else:
                    requested, phase = expert.act(step)
                    if len(requested) != 7:
                        raise ValueError("Expert must return exactly seven action values")
                    response = {"type": "joint_delta", "values": list(requested[:6]),
                                "gripper": float(requested[6])}
            finally:
                act_seconds += time.monotonic() - call_start
            if entrant and act_seconds >= 90.0:
                raise TimeoutError("Local act transport used the 90-second budget")
            stage = "parse_action"
            hits = []
            if entrant:
                try:
                    response, _, _ = motion.clamp_action(response, env.target.tolist(), hits=hits)
                except motion.MotionViolation as exc:
                    holds[exc.reason] = holds.get(exc.reason, 0) + 1
                    response = {"type": "joint_delta", "values": [0.0] * 6, "gripper": grip}
            actions = eng.schema.parse_action(response)
            stage = "physics"
            for index, action in enumerate(actions):
                env.render = bool(entrant) and index == len(actions) - 1
                result = env.step(action)
                if trace_actions:
                    if any(abs(value) > 1e-6 for value in action.values):
                        nonzero_actions += 1
                        last_nonzero_step = env.step_count - 1
                        if first_nonzero_step is None:
                            first_nonzero_step = last_nonzero_step
                    gripper_changes += abs(float(action.gripper) - grip) > 1e-6
                grip = float(action.gripper)
                if index < len(hits):
                    motion.add_clamps(clamps, hits[index])
                motion.add_speed_scaled(clamps, result.limits)
                if result.done:
                    break
            if result.done:
                break
            observation = result.obs
        success = bool(result.success)
        end = "done" if success else "protective_stop" if env.protective_stop else "step_limit"
        report.update(status="success" if success else "failed", success=success, end_reason=end)
    except Exception as exc:
        if unsupported is not None and isinstance(exc, unsupported):
            report.update(status="unsupported", supported=False, end_reason="unsupported",
                          error=str(exc))
        elif (expert_type and stage == "act" and type(exc) is RuntimeError
              and str(exc).startswith("grasp_lost_before_")):
            report.update(status="failed", end_reason="grasp_lost", failure_code="grasp_lost", error=str(exc))
        else:
            reason = "act_budget_exceeded" if stage == "act" and isinstance(exc, TimeoutError) else "runtime_error"
            code = reason if reason == "act_budget_exceeded" else (
                "policy_error" if options.policy and stage in {"controller_load", "act", "parse_action"} else "runtime_error"
            )
            report.update(end_reason=reason, failure_code=code, error_stage=stage, error=f"{type(exc).__name__}: {exc}",
                          traceback_tail=traceback.format_exc().splitlines()[-20:])
    finally:
        if entrant:
            entrant.close()
            if trace_actions:
                report["phase_trace"] = entrant.phase_trace
                stop = next((event for event in entrant.phase_trace if event.get("stop")), None)
                report["policy_stop"] = {"step": stop["step"], "reason": stop["stop"]} if stop else None
            if report["status"] == "runtime_error" and entrant.log_tail:
                report["policy_log_tail"] = entrant.log_tail
        if env:
            if report["steps"] is not None:
                report.update(steps=env.step_count, final_state_sha256=env.state_hash(),
                              protective_stop=env.protective_stop, safety_peaks=env.safety_peaks)
            env.close()
    if trace_actions:
        report["motion_diagnostics"] = dict(nonzero_joint_actions=nonzero_actions,
                                            first_nonzero_action_step=first_nonzero_step,
                                            last_nonzero_action_step=last_nonzero_step,
                                            gripper_changes=gripper_changes)
    if result is not None:
        report["score"] = float(result.score)
        if report["success"]:
            report.update(precision=float(result.quality), quality_limit=result.quality_limit)
    report.update(last_phase=phase, clamps=clamps, actions_clamped=bool(clamps), held_steps=holds,
                  policy_calls=calls, act_seconds=round(act_seconds, 6),
                  wall_seconds=round(time.monotonic() - start, 6))
    return report


def mean_field(rows, field):
    values = [row[field] for row in rows if row[field] is not None]
    return dict(n=len(values), mean=round(statistics.fmean(values), 6) if values else None)


def summarize(rows):
    counts = Counter(row["status"] for row in rows)
    supported = [row for row in rows if row["supported"]]
    rolled = [row for row in rows if row["steps"] is not None and row["steps"] > 0]
    successful = [row for row in rows if row["success"]]
    return {
        "attempted": len(rows),
        "status_counts": {status: counts[status] for status in STATUSES},
        "supported": len(supported),
        "success_over_attempted": dict(numerator=len(successful), denominator=len(rows)),
        "success_over_supported": dict(numerator=len(successful), denominator=len(supported)),
        "precision_over_successes": mean_field(successful, "precision"),
        "steps_over_applied_rollouts": mean_field(rolled, "steps"),
        "steps_over_successes": mean_field(successful, "steps"),
        "score_over_scored": mean_field(rows, "score"),
        "protective_stops": sum(row["protective_stop"] is not None for row in rows),
    }


def reduce_rows(rows, tasks):
    by_task = {task: [] for task in tasks}
    for row in rows:
        by_task[row["task"]].append(row)
    return {task: summarize(group) for task, group in by_task.items()}


def run(options):
    from data_pipeline.sim import engine

    for name in ("bundle", "engine", "expert_source", "policy", "weights", "sdk_path", "out"):
        value = getattr(options, name)
        if value is not None:
            setattr(options, name, value.resolve())
    if options.policy:
        # Reject an entrant rooted in the evaluator tree or its parent and any private path in the entrant.
        private = (ROOT, options.bundle, options.engine, options.out)
        if any(options.policy == p or options.policy in p.parents for p in private):
            raise ValueError("Keep the entrant export separate from evaluator inputs and outputs")
        if ROOT in options.policy.parents:
            raise ValueError("Use a clean entrant export outside the evaluation checkout")
    verify_pack(options.engine, options.bundle)
    pack = options.bundle / "packs/coverage"
    tasks = (pack / "tasks.txt").read_text().split()
    manifest = json.loads((options.bundle / "manifest.json").read_text())
    if len(tasks) != 71 or len(set(tasks)) != 71 or set(tasks) != {t["task_id"] for t in manifest["tasks"]}:
        raise ValueError("Expected exactly the 71 registered coverage tasks")
    os.environ.update(RC_SAFETY_STOP="enforce", RC_RENDER_OFFSAMPLES="0",
                      OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1")
    eng = engine.load(options.engine)
    if options.panel == "public":
        tasks = list(PUBLIC_TASKS)
    if options.task:
        if len(options.task) != len(set(options.task)) or not set(options.task) <= set(tasks):
            raise ValueError("Duplicate or unknown coverage task")
        tasks = [task for task in tasks if task in options.task]
    if options.panel == "public":
        from rc_engine.tasks import builtin_catalog

        if tuple(builtin_catalog().defaults) != PUBLIC_TASKS:
            raise ValueError("Organiser public task mapping changed")
    seeds = options.seeds
    if len(seeds) != len(set(seeds)) or not set(seeds) <= set(manifest["reserved_seeds"]):
        raise ValueError("Seeds must be unique and reserved by the coverage manifest")
    cases = [(task, seed) for task in tasks for seed in seeds]
    if options.expert:
        expert_files = file_hashes(options.expert_source / "data_pipeline", "*.py")
        if not expert_files:
            raise ValueError("Missing data_pipeline source")
        controller = dict(kind="simulator_truth_expert", entry_point=options.expert,
                          revision=options.controller_revision or revision(options.expert_source),
                          files_sha256=expert_files)
    else:
        policy_manifest = json.loads((options.policy / "manifest.json").read_text())
        if (policy_manifest["schema_version"], policy_manifest["contract"]) != (3, "v0"):
            raise ValueError("Entrant must declare schema 3 and contract v0")
        options.entry_point = policy_manifest["entry_point"]
        controller = dict(kind="observation_only_policy", entry_point=options.entry_point,
                          revision=options.controller_revision, files_sha256=file_hashes(options.policy),
                          weight_sha256=file_hashes(options.weights),
                          sdk_sha256=file_hashes(options.sdk_path / "rc_sdk", "*.py") if options.sdk_path else None)
    controller["fingerprint_sha256"] = object_hash(controller)
    coverage_fingerprint = file_hashes(pack)
    options.out.mkdir(parents=True, exist_ok=False)
    report = {
        "protocol": "modular-coverage-physics-v1",
        "harness_revision": revision(ROOT),
        "harness_sha256": {p.name: sha(p) for p in (Path(__file__), Path(__file__).with_name("coverage_policy.py"))},
        "runtime": dict(engine.provenance(eng), render_offsamples=0,
                        motion_sha256=sha(options.engine.parent / "runner/rc_runner/motion.py")),
        "controller": controller,
        "manifest_sha256": sha(options.bundle / "manifest.json"),
        "coverage_pack_sha256": coverage_fingerprint,
        "case_config": dict(panel=options.panel, tasks=tasks, seeds=seeds, profile=options.profile,
                            safety="enforce", max_steps=options.cap, expected=len(cases)),
    }
    (options.out / "run.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    completed = {}
    started = time.monotonic()
    with ProcessPoolExecutor(max_workers=options.workers, mp_context=multiprocessing.get_context("spawn"),
                             initializer=init_worker, initargs=(options,)) as pool:
        futures = {pool.submit(run_case, case): case for case in cases}
        with (options.out / "episodes.jsonl").open("x", buffering=1) as journal:
            for future in as_completed(futures):
                task, seed = case = futures[future]
                try:
                    row = future.result()
                except Exception as exc:
                    row = case_row(task, seed, options.profile)
                    row.update(end_reason="runtime_error", failure_code="worker_error", error_stage="worker",
                               error=f"{type(exc).__name__}: {exc}")
                completed[case] = row
                journal.write(json.dumps(row, sort_keys=True, allow_nan=False) + "\n")
                if len(completed) % 32 == 0 or len(completed) == len(cases):
                    print(f"{len(completed)}/{len(cases)}", flush=True)
    rows = [completed[case] for case in cases]
    summary = dict(report, elapsed_seconds=round(time.monotonic() - started, 3),
                   summary=summarize(rows), per_task=reduce_rows(rows, tasks))
    if options.panel == "public":
        failed_gate = [{"task": row["task"], "seed": row["seed"]} for row in rows
                       if not (row["success"] and row["precision"] >= 0.90 and row["steps"] < 400)]
        full = (tuple(tasks) == PUBLIC_TASKS and tuple(seeds) == PUBLIC_SEEDS
                and options.profile == "public" and options.cap == 1200 and options.policy is not None)
        summary["public_acceptance"] = dict(eligible=full, passed=full and not failed_gate,
                                            minimum_precision=0.90, maximum_steps_exclusive=400,
                                            failed_cases=failed_gate)
    (options.out / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    print(json.dumps(summary["summary"]), flush=True)
    if summary["summary"]["status_counts"]["runtime_error"]:
        return 1
    acceptance = summary.get("public_acceptance", {})
    return 2 if acceptance.get("eligible") and not acceptance["passed"] else 0


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    ctrl = cli.add_mutually_exclusive_group(required=True)
    ctrl.add_argument("--expert", metavar="MODULE:CLASS")
    ctrl.add_argument("--policy", type=Path, help="Standalone exported entrant directory")
    cli.add_argument("--expert-source", type=Path, default=ROOT)
    cli.add_argument("--controller-revision", help="Revision label for an archived source or policy export")
    cli.add_argument("--weights", type=Path)
    cli.add_argument("--policy-python", type=Path, default=Path(sys.executable),
                     help="Entrant interpreter. Defaults to the engine interpreter.")
    cli.add_argument("--sdk-path", type=Path, help="Optional directory containing the installed/source rc_sdk package")
    cli.add_argument("--engine", required=True, type=Path)
    cli.add_argument("--bundle", type=Path, default=ROOT / "configs/modular_coverage")
    cli.add_argument("--out", required=True, type=Path)
    cli.add_argument("--panel", choices=("coverage", "public"), default="coverage")
    cli.add_argument("--task", action="append", help="Subset for diagnostic pairs. Omit for a full panel.")
    cli.add_argument("--seeds", nargs="+", type=int)
    cli.add_argument("--profile", choices=("eval", "public"))
    cli.add_argument("--cap", type=int, default=1200)
    cli.add_argument("--workers", type=int, default=2)
    options = cli.parse_args()
    if options.seeds is None:
        options.seeds = PUBLIC_SEEDS if options.panel == "public" else DEFAULT_SEEDS
    if options.profile is None:
        options.profile = "public" if options.panel == "public" else "eval"
    if not 1 <= options.cap <= 1200 or not 1 <= options.workers <= 8:
        cli.error("Expected cap 1..1200 and local workers 1..8")
    options.policy_python = options.policy_python.absolute()
    if options.policy and not options.policy_python.is_file():
        cli.error("--policy-python must be a local interpreter")
    if options.policy and (not options.weights or not options.weights.is_dir()):
        cli.error("--policy requires a local --weights directory")
    raise SystemExit(run(options))


if __name__ == "__main__":
    main()
