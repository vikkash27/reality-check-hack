"""Detached CPU evaluation on the pinned public and authored practice engine."""
from __future__ import annotations

from functools import lru_cache
import json
import os
from pathlib import Path
import re
import resource
import runpy
import sys
import time
from types import SimpleNamespace

import modal

from evaluation.modular_skills import coverage as physics
from evaluation.modular_skills.coverage_batch import (
    case_bank, case_path, controller_identity, import_committed_run, import_rows, read, save, select, trained_release,
    verify_resume,
)

ROOT = Path(__file__).resolve().parents[2]
BUNDLE = "configs/modular_coverage"
VOLUME = os.environ.get("RC_E_RESULTS_VOLUME", "rc-eval-coverage")
PREFIX = "evaluation/modular-skills"
TIMEOUT = 300
CASE_RETRIES = 2
CPU = 2
MEMORY_MB = 4096
CASE_RESERVATION = (CPU * .04730 + MEMORY_MB / 1024 * .008) * TIMEOUT / 3600 * (1 + CASE_RETRIES)
DRIVER_RESERVATION = (.25 * .04730 + .5 * .008) * 2700 / 3600
app = modal.App("rc-coverage-e")
volume = modal.Volume.from_name(VOLUME)


def local_inputs():
    pack = Path(os.environ.get("RC_E_PACK", ROOT / ".local/contestant-pack")).resolve()
    policy = Path(os.environ["RC_E_POLICY"]).resolve()
    weights = Path(os.environ["RC_E_WEIGHTS"]).resolve()
    for path in (pack, policy, weights):
        if not path.is_dir():
            raise ValueError(f"Evaluation input does not exist: {path}")
    if any(a == b or a in b.parents for a in (policy, weights) for b in (pack, ROOT)):
        raise ValueError("Keep the policy and weight exports separate from the evaluator")
    return pack, policy, weights


def exclude(path):
    return bool({".git", ".venv", "__pycache__", ".DS_Store"}.intersection(path.parts))


def evaluation_image():
    base = modal.Image.debian_slim(python_version="3.11")
    if not modal.is_local():
        return base
    pack, policy, weights = local_inputs()
    image = (
        base.apt_install("libegl1", "libgl1", "libglx-mesa0", "libgl1-mesa-dri", "libosmesa6")
        .pip_install_from_requirements(str(ROOT / "rc-modal/engine-requirements.txt"))
        .pip_install("opencv-contrib-python-headless==4.13.0.92", "onnxruntime==1.32.0")
        .env({"PYTHONPATH": "/evaluator", "MUJOCO_GL": "osmesa", "PYOPENGL_PLATFORM": "osmesa",
              "RC_SAFETY_STOP": "enforce", "RC_RENDER_OFFSAMPLES": "0", "LP_NUM_THREADS": "2",
              "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "PYTHONDONTWRITEBYTECODE": "1",
              "RC_E_RESULTS_VOLUME": VOLUME})
        .add_local_dir(pack / "engine", "/pack/engine", ignore=exclude)
        .add_local_dir(pack / "runner/rc_runner", "/pack/runner/rc_runner", ignore=exclude)
        .add_local_dir(pack / "starter/rc_sdk", "/pack/starter/rc_sdk", ignore=exclude)
        .add_local_dir(ROOT / BUNDLE, f"/evaluator/{BUNDLE}", ignore=exclude)
        .add_local_dir(ROOT / "data_pipeline/sim", "/evaluator/data_pipeline/sim", ignore=exclude)
        .add_local_dir(policy, "/entrant", ignore=exclude)
        .add_local_dir(weights, "/weights", ignore=exclude)
    )
    for name in ("PUBLISHED_FROM", *read(ROOT / BUNDLE / "manifest.json")["participant_pack"]["reference_files"]):
        image = image.add_local_file(pack / name, "/pack/" + name)
    for name in ("__init__", "coverage", "coverage_policy", "coverage_compare", "coverage_batch"):
        entry = f"evaluation/modular_skills/{name}.py"
        image = image.add_local_file(ROOT / entry, "/evaluator/" + entry)
    return image


image = evaluation_image()


@lru_cache(maxsize=2)
def initialize(panel, revision):
    from data_pipeline.sim import engine

    bundle = Path("/evaluator") / BUNDLE
    pack = Path("/pack")
    options = SimpleNamespace(
        bundle=bundle, engine=pack / "engine", panel=panel,
        profile="public" if panel == "public" else "eval",
        cap=1200, trace_actions=True, expert=None, policy=Path("/entrant"),
        weights=Path("/weights"), sdk_path=pack / "starter/rc_sdk",
        policy_python=Path(sys.executable),
    )
    physics.verify_pack(options.engine, bundle)
    identity = controller_identity(options.policy, options.weights, options.sdk_path, revision)
    options.entry_point = identity["entry_point"]
    eng = engine.load(options.engine)
    provenance = dict(engine.provenance(eng), render_offsamples=0,
                      motion_sha256=physics.sha(pack / "runner/rc_runner/motion.py"))
    return options, identity, provenance


@app.function(image=image, volumes={"/data": volume}, cpu=CPU, memory=MEMORY_MB,
              timeout=TIMEOUT, max_containers=64, scaledown_window=2, retries=CASE_RETRIES,
              block_network=True)
def evaluate_case(case, output, controller_sha, revision, expected_engine, attempt_id):
    started = time.monotonic()
    cpu_started = time.process_time()
    children = resource.getrusage(resource.RUSAGE_CHILDREN)
    child_cpu_started = children.ru_utime + children.ru_stime
    panel, task, seed = case
    path = case_path(Path(output), case)
    if path.is_file():
        return {"case": case, "cached": True}
    print(json.dumps({"coverage_case": case, "stage": "setup"}), flush=True)
    options, identity, provenance = initialize(panel, revision)
    actual_engine = {key: provenance[key] for key in expected_engine}
    if identity["fingerprint_sha256"] != controller_sha or actual_engine != expected_engine:
        raise ValueError("CPU runtime does not match frozen evaluation inputs")
    if panel == "public" and task not in physics.PUBLIC_TASKS:
        raise ValueError("Non-public task in public panel")
    physics.init_worker(options)
    setup = time.monotonic() - started
    print(json.dumps({"coverage_case": case, "stage": "rollout", "setup_s": round(setup, 3)}), flush=True)
    row = physics.run_case((task, seed))
    children = resource.getrusage(resource.RUSAGE_CHILDREN)
    timings = {
        "setup_seconds": round(setup, 6),
        "process_cpu_seconds": round(time.process_time() - cpu_started, 6),
        "child_cpu_seconds": round(children.ru_utime + children.ru_stime - child_cpu_started, 6),
        "affinity_cpus": len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None,
    }
    record = {"row": row, "runtime": provenance, "source": "modal", "timings": timings,
              "call_id": modal.current_function_call_id(), "attempt_id": attempt_id}
    save(path, record)
    print(json.dumps({"coverage_case": case, "stage": "commit", "rollout_s": row["wall_seconds"]}), flush=True)
    commit_started = time.monotonic()
    volume.commit()
    return {"case": case, "commit_seconds": round(time.monotonic() - commit_started, 6)}


@app.function(image=image, volumes={"/data": volume}, cpu=.25, memory=512,
              timeout=2700, scaledown_window=2, retries=0)
def evaluate(spec, requested, imported):
    started = time.monotonic()
    output = Path("/data") / PREFIX / spec["run_id"]
    call_id = modal.current_function_call_id()
    receipt = output / "launches" / f"{call_id}.json"
    run_path = output / "run.json"
    if run_path.is_file():
        verify_resume(read(run_path), spec)
    else:
        save(run_path, spec)
    for case, record in imported:
        path = case_path(output, case)
        if not path.is_file():
            save(path, record)
    missing = [case for case in requested if not case_path(output, case).is_file()]
    launch = {"call_id": call_id, "requested": len(requested), "queued": len(missing),
              "previously_completed": len(requested) - len(missing), "queued_cases": missing,
              "launcher_sha256": spec["launcher_sha256"], "case_retries": CASE_RETRIES,
              "reservation_usd": round(len(missing) * CASE_RESERVATION + DRIVER_RESERVATION, 2)}
    save(receipt, launch)
    volume.commit()
    print(json.dumps({key: value for key, value in launch.items() if key != "queued_cases"}), flush=True)
    args = [(case, str(output), spec["controller"]["fingerprint_sha256"],
             spec["controller"]["revision"], spec["engine_identity"], call_id) for case in missing]
    errors = []
    completed = 0
    commit_seconds = {}
    results = evaluate_case.starmap(args, return_exceptions=True) if args else ()
    for case, result in zip(missing, results, strict=True):
        if isinstance(result, Exception):
            errors.append({"case": case, "error": repr(result)})
        else:
            completed += 1
            if "commit_seconds" in result:
                commit_seconds["/".join(map(str, case))] = result["commit_seconds"]
    volume.reload()
    launch.update(completed=completed, infrastructure_errors=errors, commit_seconds=commit_seconds,
                  wall_seconds=round(time.monotonic() - started, 2))
    save(receipt, launch)
    volume.commit()
    return launch


def build_spec(run_id, revision):
    pack, policy, weights = local_inputs()
    bundle = ROOT / BUNDLE
    physics.verify_pack(pack / "engine", bundle)
    engine_id = runpy.run_path(str(pack / "engine/rc_engine/build_id.py"))["engine_image_id"]
    cases, splits = case_bank(bundle)
    return {
        "run_id": run_id,
        "protocol": "modular-coverage-physics-v1",
        "controller": controller_identity(policy, weights, pack / "starter/rc_sdk", revision),
        "engine_identity": {
            "engine_image_id": engine_id(pack / "engine"),
            "motion_sha256": physics.sha(pack / "runner/rc_runner/motion.py"),
            "engine_uv_lock_sha256": physics.sha(pack / "engine/uv.lock"),
            "bundle_published_from": (pack / "PUBLISHED_FROM").read_text().strip(),
            "mujoco": "4.0.1", "render_offsamples": 0,
        },
        "harness_sha256": {p.name: physics.sha(p) for p in
                           (Path(physics.__file__), Path(physics.__file__).with_name("coverage_policy.py"))},
        "launcher_sha256": {p.name: physics.sha(p) for p in
                            (Path(__file__), Path(__file__).with_name("coverage_batch.py"))},
        "manifest_sha256": physics.sha(bundle / "manifest.json"),
        "coverage_pack_sha256": physics.file_hashes(bundle / "packs/coverage"),
        "cases": [list(case) for case in cases], "splits": splits,
    }


@app.local_entrypoint()
def launch(run_id: str, revision: str, max_spend_usd: float, stage: str = "full",
           imports: str = "", receipt: str = "", trained_receipt: str = "",
           carry_over: str = ""):
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]{2,90}", run_id):
        raise ValueError("Use a unique alphanumeric run ID")
    if stage not in {"smoke", "priority", "held-out", "full"}:
        raise ValueError("Expected smoke, priority, held-out or full")
    spec = build_spec(run_id, revision)
    weights = local_inputs()[2]
    if (weights / "modular_perception.json").is_file() and not trained_receipt:
        raise ValueError("Pass --trained-receipt to evaluate a learned perception snapshot")
    if trained_receipt and VOLUME == "rc-data":
        raise ValueError("Use the dedicated evaluation Volume for trained result writes")
    if trained_receipt:
        spec["trained_candidate"] = trained_release(Path(trained_receipt), spec["controller"], weights)
    imported = import_rows(spec, [Path(path) for path in imports.split(",") if path])
    if carry_over:
        if VOLUME == "rc-data" or imports:
            raise ValueError("Carry a complete read-only snapshot into the dedicated Volume")
        imported = import_committed_run(spec, Path(carry_over))
    requested = select([tuple(case) for case in spec["cases"]], spec["splits"], stage)
    worst_case = len(set(requested) - imported.keys()) * CASE_RESERVATION + DRIVER_RESERVATION
    if not worst_case <= max_spend_usd <= 80.0:
        raise ValueError(f"Reserve ${worst_case:.2f} within remaining lane capacity before launch")
    call = evaluate.spawn(spec, requested, list(imported.items()))
    details = {
        "app_id": app.app_id, "call_id": call.object_id,
        "output": f"{VOLUME}:/{PREFIX}/{run_id}", "stage": stage,
        "controller_sha256": spec["controller"]["fingerprint_sha256"],
        "requested": len(requested), "imported": len(imported),
        "worst_case_usd": round(worst_case, 2),
    }
    if receipt:
        save(Path(receipt), details)
    print(json.dumps(details), flush=True)
