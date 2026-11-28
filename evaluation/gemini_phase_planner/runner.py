"""Paired CPU MuJoCo pilot harness for the Gemini Neon AMP phase planner.

Runs three matched arms on identical predeclared resets:
  1. baseline             -- frozen 7dc723c executor without recovery
  2. handcrafted_recovery -- DEX-10 verified_reacquire VerifiedPolicy
  3. gemini_phase_planner -- frozen 7dc723c executor + fixed geometric primitives
                             driven by frozen blind multimodal planner decisions

Phases:
  --phase planner       Run ONLY the planner arm in blind mode; emits blind packets
                        for undecided checkpoints and exits cleanly without revealing
                        seeds, conditions, or ground truth.
  --phase evaluate      Verify all decisions are frozen, run all 3 arms on identical
                        resets, check pairing hashes, and archive verified compact outputs.
  --phase distill-train Same blind planner + verified execution on the completely
                        disjoint distill_train parents, exporting student distillation JSONL.
"""
from __future__ import annotations

import argparse
import base64
from collections import Counter
from contextlib import contextmanager
from dataclasses import replace
from hashlib import sha256
from http.client import HTTPConnection
import importlib
import io
import json
import os
from pathlib import Path
import random
import shutil
import subprocess
import sys
import tarfile
from threading import Thread
from time import perf_counter
from typing import Any

import cv2
import numpy as np

from data_pipeline.sim import engine
from rc_sdk.server import PolicyServer, import_policy

from .distillation import assert_disjoint_parents, build_decision_records, write_jsonl
from .interface import DecisionStore, sha256_text

REPO_ROOT = Path(__file__).resolve().parents[2]
PROTOCOL_PATH = Path(__file__).with_name("protocol.json")
VERIFIED_REACQUIRE_EXPORT = REPO_ROOT / "evaluation/challengers/verified_reacquire/export.py"


def load_protocol() -> dict[str, Any]:
    return json.loads(PROTOCOL_PATH.read_text())


def protocol_sha256() -> str:
    return sha256(PROTOCOL_PATH.read_bytes()).hexdigest()


def blind_case_mapping(protocol: dict[str, Any], split_key: str) -> list[dict[str, Any]]:
    """Deterministically shuffle episodes into opaque blind case IDs."""
    section = protocol[split_key]
    episodes = list(section["episodes"])
    rng = random.Random(protocol["blind_shuffle_seed"] + (0 if split_key == "heldout_eval" else 997))
    indices = list(range(len(episodes)))
    rng.shuffle(indices)
    prefix = "CASE" if split_key == "heldout_eval" else "TRAIN"
    mapping = []
    for opaque_idx, ep_idx in enumerate(indices, start=1):
        ep = episodes[ep_idx]
        seed = int(ep["seed"])
        parent_meta = section["parents"][str(seed)]
        mapping.append({
            "case_id": f"{prefix}_{opaque_idx:02d}",
            "seed": seed,
            "room": parent_meta["room"],
            "condition": ep["condition"],
        })
    return mapping


def digest_bytes(data: bytes) -> str:
    return sha256(data).hexdigest()


def digest_tree(root: Path) -> str:
    parts = []
    for f in sorted(root.rglob("*")):
        if f.is_file() and f.suffix in (".json", ".py") and "__pycache__" not in f.parts:
            parts.append(str(f.relative_to(root)) + digest_bytes(f.read_bytes()))
    return digest_bytes("".join(parts).encode())


def materialize_sources(work_dir: Path, protocol: dict[str, Any]) -> dict[str, Path]:
    """Create clean baseline, handcrafted_recovery, and gemini_phase_planner source trees."""
    arms_dir = work_dir / "sources"
    if arms_dir.exists():
        shutil.rmtree(arms_dir)
    arms_dir.mkdir(parents=True)

    base_commit = protocol["baseline_commit"]
    archive = subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "archive", "--format=tar", base_commit]
    )

    def extract_base(dest: Path) -> None:
        dest.mkdir(parents=True, exist_ok=False)
        with tarfile.open(fileobj=io.BytesIO(archive), mode="r:") as tar:
            tar.extractall(dest, filter="data")

    baseline_dir = arms_dir / "baseline"
    extract_base(baseline_dir)

    handcrafted_dir = arms_dir / "handcrafted_recovery"
    subprocess.run(
        [sys.executable, str(VERIFIED_REACQUIRE_EXPORT), str(handcrafted_dir)],
        check=True,
    )

    planner_dir = arms_dir / "gemini_phase_planner"
    extract_base(planner_dir)
    manifest = planner_dir / "manifest.json"
    cfg = json.loads(manifest.read_text())
    cfg["entry_point"] = "evaluation.gemini_phase_planner.primitives:GeminiPhasePlannedPolicy"
    manifest.write_text(json.dumps(cfg, indent=2) + "\n")

    return {
        "baseline": baseline_dir,
        "handcrafted_recovery": handcrafted_dir,
        "gemini_phase_planner": planner_dir,
    }


def _clear_policy_modules() -> None:
    """Clear imported submission modules so switching arm source dirs stays isolated."""
    drop_prefixes = (
        "transfer_dispatch",
        "combined",
        "fastener_goals",
        "fixture",
        "bolt_transport",
        "hybrid",
        "verified_reacquire",
        "challenger",
        "kinematics",
        "vision",
        "tray",
        "washer",
        "parameters",
        "registration",
        "clipped_tray",
        "kit_choice",
        "washer_rim",
        "evaluation.gemini_phase_planner.primitives",
    )
    for name in list(sys.modules):
        if any(name == p or name.startswith(p + ".") for p in drop_prefixes):
            del sys.modules[name]
    importlib.invalidate_caches()


@contextmanager
def policy_endpoint(source: Path, env_overrides: dict[str, str] | None = None):
    _clear_policy_modules()
    source_str = str(source.resolve())
    saved_env: dict[str, str | None] = {}
    for key, val in (env_overrides or {}).items():
        saved_env[key] = os.environ.get(key)
        os.environ[key] = val
    sys.path.insert(0, source_str)
    try:
        entry = json.loads((source / "manifest.json").read_text())["entry_point"]
        policy = import_policy(entry)
        server = PolicyServer(0, policy)
        start = perf_counter()
        server.start_load()
        server._load_thread.join(60)
        if not server.ready.is_set():
            raise RuntimeError("Policy failed readiness") from server.load_error
        load_seconds = perf_counter() - start
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        client = HTTPConnection("127.0.0.1", server.server_port, timeout=90)
        try:
            yield policy, client, load_seconds
        finally:
            client.close()
            server.shutdown()
            server.server_close()
            thread.join()
    finally:
        if source_str in sys.path:
            sys.path.remove(source_str)
        for key, prev in saved_env.items():
            if prev is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = prev


def http_act(client: HTTPConnection, packet: dict[str, Any], remaining: float) -> tuple[dict[str, Any], float]:
    start = perf_counter()
    client.timeout = remaining
    client.request("POST", "/act", json.dumps(packet), {"Content-Type": "application/json"})
    response = client.getresponse()
    body = json.loads(response.read())
    assert response.status == 200, body
    assert response.getheader("X-RC-Episode-Id") == body["episode_id"] == packet["episode_id"]
    assert int(response.getheader("X-RC-Step")) == body["step"] == packet["step"]
    return body["action"], perf_counter() - start


def run_episode(
    eng: Any,
    client: HTTPConnection,
    policy: Any,
    *,
    case_id: str,
    seed: int,
    room: str,
    condition: str,
    stop_on_pending: bool = False,
) -> dict[str, Any]:
    env = eng.TabletopEnv("bolt_to_tray")
    try:
        env.render = True
        env.configure_episode("three_view", 1200, None)
        raw = env.reset(seed, options={"profile": "public", "room": room})
        target = env.task.goals[0].part
        if condition == "seated":
            env.goal_scene(env.data)
            eng.mujoco.mj_forward(env.model, env.data)
            env._settle(80)
            raw = env._obs()
            assert env.evaluate().success_now

        goals = {g.part for g in env.task.goals}
        names = [p.name for p in env.task.parts] + list(env.active_clutter)
        wrong = set(names) - goals
        initial = {name: env.part_pose(name)[0] for name in names}
        max_move = dict.fromkeys(names, 0.0)
        contacts: Counter[str] = Counter()
        lifts: Counter[str] = Counter()
        clamps: Counter[str] = Counter()
        close_checks = []
        before_retry = None
        stage = "detect"
        stages: list[list[Any]] = []
        first: dict[str, int] = {}
        action_hash = sha256()
        applied_hash = sha256()
        act_times: list[float] = []
        injections: list[int] = []
        obscured_calls: list[int] = []

        ok, blank = cv2.imencode(".jpg", np.full((360, 640, 3), 82, np.uint8))
        assert ok
        grey_b64 = base64.b64encode(blank).decode()

        state_hash = env.state_hash()
        started = perf_counter()
        pixels_hash = ""
        pending = None
        end = "step_limit"
        result = None

        while True:
            step = env.step_count
            packet = eng.schema.encode_obs(env.spec, step, raw, 90)
            packet.update(episode_id="episode", task_id="tabletop")

            # Apply predeclared sensor-obscuration conditions strictly during post-close phases.
            if stage in {"lift", "high", "reobserve", "transfer"}:
                if condition in ("right_obscured_miss", "right_obscured_clean"):
                    packet["images"] = dict(packet["images"], right=grey_b64)
                    obscured_calls.append(step)
                elif condition == "all_obscured_miss":
                    packet["images"] = {
                        "wrist": grey_b64,
                        "left": grey_b64,
                        "right": grey_b64,
                    }
                    obscured_calls.append(step)

            if step == 0:
                pixels_hash = digest_bytes(
                    "".join(packet["images"][k] for k in ("left", "right", "wrist")).encode()
                )

            req_start = perf_counter()
            try:
                response, elapsed = http_act(client, packet, 90.0 - sum(act_times))
            except TimeoutError:
                act_times.append(perf_counter() - req_start)
                end = "act_budget_exceeded"
                break
            act_times.append(elapsed)
            if sum(act_times) >= 90.0:
                end = "act_budget_exceeded"
                break

            diag = policy.diagnostics()
            if stop_on_pending and diag.get("pending_decision") is not None:
                pending = diag["pending_decision"]
                end = "pending_decision"
                break

            action_hash.update(json.dumps(response, sort_keys=True).encode())
            stage = diag.get("stage", "unknown")
            if not stages or stage != stages[-1][1]:
                stages.append([step, stage])
                first.setdefault(stage, step)
                if stage.split("/")[-1] in ("close", "head_close"):
                    xy = np.asarray(packet["proprio"]["ee_pos"][:2])
                    distances = {
                        name: float(np.linalg.norm(env.part_pose(name)[0][:2] - xy))
                        for name in names
                    }
                    nearest = min(distances, key=distances.get)
                    close_checks.append({
                        "step": step,
                        "nearest": nearest,
                        "xy_error_m": round(distances[nearest], 5),
                        "near_wrong_part": nearest in wrong and distances[nearest] < 0.04,
                    })
                if stage == "retry" and before_retry is None:
                    before_retry = {
                        "step": step,
                        "contacts": dict(contacts),
                        "contact_lift_m": {k: round(v, 5) for k, v in lifts.items()},
                    }

            commands = eng.schema.parse_action(response)
            for i, cmd in enumerate(commands):
                t = env.step_count
                # Reproduce DEX-10 verified_reacquire forced-open fault window identically.
                if condition in ("miss", "right_obscured_miss", "all_obscured_miss") and (
                    (stage in ("close", "head_close") and t < first[stage] + 30)
                    or (stage in ("lift", "extract") and t < first[stage] + 12)
                ):
                    cmd = replace(cmd, gripper=1.0)
                    injections.append(t)
                applied_hash.update(np.array([*cmd.values, cmd.gripper], dtype="<f8").tobytes())
                env.render = i == len(commands) - 1
                result = env.step(cmd)
                if hasattr(result, "limits") and result.limits:
                    for lk, lv in result.limits.get("speed_scaled", {}).items():
                        clamps[lk] += int(lv)
                touching = env._contact_parts()
                for name in names:
                    diff = env.part_pose(name)[0] - initial[name]
                    max_move[name] = max(max_move[name], float(np.linalg.norm(diff)))
                    if name in touching:
                        contacts[name] += 1
                        lifts[name] = max(lifts[name], float(diff[2]))
                if result.done:
                    break
            if result is not None and result.done:
                end = (
                    "protective_stop"
                    if env.protective_stop
                    else "done"
                    if result.success
                    else "step_limit"
                )
                break
            raw = result.obs

        if end == "pending_decision":
            return {"case_id": case_id, "end": "pending_decision", "pending_decision": pending}

        terminal = env.evaluate()
        if result is None or end == "act_budget_exceeded":
            result = env._result(raw, False, terminal)
        final_diag = policy.diagnostics() if stages else {}
        trace = final_diag.get("planner_trace", [])
        final_skill = trace[-1]["decision"]["skill"] if trace else None
        return {
            "case_id": case_id,
            "seed": seed,
            "room": env.episode.room,
            "condition": condition,
            "target": target,
            "instruction": packet["instruction"],
            "initial_state": state_hash,
            "initial_images": pixels_hash,
            "elapsed_s": round(perf_counter() - started, 3),
            "success": end == "done",
            "end": end,
            "score": round(float(result.score), 4),
            "steps": int(env.step_count),
            "hold": int(env.hold),
            "calls": len(act_times),
            "http_total_s": round(sum(act_times), 4),
            "http_p95_s": round(float(np.percentile(act_times, 95)), 4) if act_times else 0.0,
            "protective_stop": env.protective_stop,
            "safety_peaks": {k: round(float(v), 4) for k, v in env.safety_peaks.items()},
            "clamps": dict(clamps),
            "actions": action_hash.hexdigest(),
            "applied_commands": applied_hash.hexdigest(),
            "stages": stages,
            "attempts": len(close_checks),
            "close_checks": close_checks,
            "before_first_retry": before_retry,
            "verification": final_diag.get("verification", []),
            "planner_trace": trace,
            "planner_retries": int(final_diag.get("planner_retries", 0)),
            "planner_reobserves": int(final_diag.get("planner_reobserves", 0)),
            "final_planner_skill": final_skill,
            "contact_steps": dict(contacts),
            "contact_lift_m": {k: round(float(v), 5) for k, v in lifts.items()},
            "max_displacement_m": {k: round(float(v), 5) for k, v in max_move.items()},
            "wrong_parts_touched": sorted(set(contacts) & wrong),
            "wrong_parts_moved": [n for n in names if n in wrong and max_move[n] > 0.01],
            "violations": list(terminal.violations),
            "injected_steps": injections,
            "obscured_calls": obscured_calls,
        }
    finally:
        env.close()


def phase_planner(args: argparse.Namespace, protocol: dict[str, Any], split_key: str) -> int:
    """Blind offline planner phase: prints ONLY opaque case IDs and pending packet paths."""
    os.environ["RC_WEIGHTS_DIR"] = str(args.weights.resolve())
    os.environ["RC_SAFETY_STOP"] = "measure"
    eng = engine.load(args.engine)
    assert engine.provenance(eng)["bundle_published_from"] == protocol["pack_published_from"]

    sources = materialize_sources(args.work_dir, protocol)
    cases = blind_case_mapping(protocol, split_key)
    packets_dir = args.work_dir / f"packets_{split_key}"
    packets_dir.mkdir(parents=True, exist_ok=True)
    decisions_path = args.decisions.resolve()

    pending_list = []
    finished_count = 0
    for item in cases:
        env_overrides = {
            "RC_PLANNER_CASE_ID": item["case_id"],
            "RC_PLANNER_DECISIONS_FILE": str(decisions_path),
            "RC_PLANNER_PACKETS_DIR": str(packets_dir),
        }
        with policy_endpoint(sources["gemini_phase_planner"], env_overrides) as (policy, client, _):
            row = run_episode(
                eng,
                client,
                policy,
                case_id=item["case_id"],
                seed=item["seed"],
                room=item["room"],
                condition=item["condition"],
                stop_on_pending=True,
            )
        if row["end"] == "pending_decision":
            pending_list.append(row["pending_decision"])
        else:
            finished_count += 1

    print(f"BLIND STATUS ({split_key}): finished={finished_count}/{len(cases)} pending={len(pending_list)}")
    for p in pending_list:
        print(
            f"  PENDING {p['case_id']} d{p['decision_index']} checkpoint={p['checkpoint']} "
            f"step={p['step']} allowed={p['allowed_skills']} packet={p['packet_dir']}"
        )
    if pending_list:
        return 2
    store = DecisionStore(decisions_path)
    digest = sha256_text(decisions_path.read_text())
    print(f"ALL BLIND EPISODES COMPLETE ({split_key}): {len(store)} decisions frozen, sha256={digest}")
    return 0


def phase_evaluate(args: argparse.Namespace, protocol: dict[str, Any]) -> int:
    """Run all three matched arms on identical resets and write verified compact results."""
    os.environ["RC_WEIGHTS_DIR"] = str(args.weights.resolve())
    os.environ["RC_SAFETY_STOP"] = "measure"
    eng = engine.load(args.engine)
    prov = engine.provenance(eng)
    assert prov["bundle_published_from"] == protocol["pack_published_from"]

    decisions_path = args.decisions.resolve()
    decisions_sha = sha256_text(decisions_path.read_text())
    sources = materialize_sources(args.work_dir, protocol)
    source_hashes = {arm: digest_tree(path) for arm, path in sources.items()}
    cal_sha = digest_bytes((args.weights / "calibration.npz").read_bytes())
    assert cal_sha == protocol["calibration_npz_sha256"], f"Calibration mismatch: {cal_sha}"

    cases = blind_case_mapping(protocol, "heldout_eval")
    packets_dir = args.work_dir / "packets_heldout_eval"

    results_by_arm: dict[str, dict[str, dict[str, Any]]] = {arm: {} for arm in protocol["arms"]}
    for arm in protocol["arms"]:
        print(f"=== Evaluating arm: {arm} ===", flush=True)
        for item in cases:
            env_overrides = None
            if arm == "gemini_phase_planner":
                env_overrides = {
                    "RC_PLANNER_CASE_ID": item["case_id"],
                    "RC_PLANNER_DECISIONS_FILE": str(decisions_path),
                    "RC_PLANNER_PACKETS_DIR": str(packets_dir),
                }
            with policy_endpoint(sources[arm], env_overrides) as (policy, client, load_s):
                row = run_episode(
                    eng,
                    client,
                    policy,
                    case_id=item["case_id"],
                    seed=item["seed"],
                    room=item["room"],
                    condition=item["condition"],
                    stop_on_pending=False,
                )
            row["load_s"] = round(load_s, 4)
            results_by_arm[arm][item["case_id"]] = row
            print(
                f"  {item['case_id']} seed={item['seed']} cond={item['condition']:20s} "
                f"end={row['end']:10s} score={row['score']:6.2f} steps={row['steps']:4d} "
                f"skill={row.get('final_planner_skill')}",
                flush=True,
            )

    # Verify strict pairing invariants across all three arms on every episode.
    paired_rows = []
    for item in sorted(cases, key=lambda x: (x["seed"], x["condition"])):
        cid = item["case_id"]
        shared = {}
        arms_payload = {}
        for arm in protocol["arms"]:
            r = dict(results_by_arm[arm][cid])
            for key in ("case_id", "seed", "room", "condition", "target", "instruction", "initial_state", "initial_images"):
                val = r.pop(key)
                assert shared.setdefault(key, val) == val, f"Pairing mismatch on {cid}.{key} for {arm}"
            arms_payload[arm] = r
        paired_rows.append({**shared, "arms": arms_payload})

    # Aggregate condition-level summary.
    by_condition: dict[str, dict[str, Any]] = {}
    for row in paired_rows:
        cond = row["condition"]
        bucket = by_condition.setdefault(
            cond,
            {
                "episodes": 0,
                **{
                    arm: {
                        "successes": 0,
                        "mean_score": 0.0,
                        "wrong_part_episodes": 0,
                        "protective_stops": 0,
                        "http_total_s": 0.0,
                    }
                    for arm in protocol["arms"]
                },
            },
        )
        bucket["episodes"] += 1
        for arm in protocol["arms"]:
            ar = row["arms"][arm]
            bucket[arm]["successes"] += int(ar["success"])
            bucket[arm]["mean_score"] += float(ar["score"])
            bucket[arm]["wrong_part_episodes"] += int(bool(ar["wrong_parts_touched"]))
            bucket[arm]["protective_stops"] += int(bool(ar["protective_stop"]))
            bucket[arm]["http_total_s"] += float(ar["http_total_s"])
    for cond, bucket in by_condition.items():
        n = bucket["episodes"]
        for arm in protocol["arms"]:
            bucket[arm]["mean_score"] = round(bucket[arm]["mean_score"] / n, 3)
            bucket[arm]["http_total_s"] = round(bucket[arm]["http_total_s"], 4)

    totals = {}
    for arm in protocol["arms"]:
        arm_rows = [r["arms"][arm] for r in paired_rows]
        totals[arm] = {
            "episodes": len(arm_rows),
            "successes": sum(int(r["success"]) for r in arm_rows),
            "mean_score": round(sum(float(r["score"]) for r in arm_rows) / len(arm_rows), 3),
            "wrong_part_episodes": sum(int(bool(r["wrong_parts_touched"])) for r in arm_rows),
            "protective_stops": sum(int(bool(r["protective_stop"])) for r in arm_rows),
            "max_http_s": round(max(float(r["http_total_s"]) for r in arm_rows), 4),
            "total_http_s": round(sum(float(r["http_total_s"]) for r in arm_rows), 4),
        }

    # Count planner skills actually executed.
    skill_counts: Counter[str] = Counter()
    checkpoint_counts: Counter[str] = Counter()
    for row in paired_rows:
        for step_rec in row["arms"]["gemini_phase_planner"]["planner_trace"]:
            skill_counts[step_rec["decision"]["skill"]] += 1
            checkpoint_counts[step_rec["packet"]["checkpoint"]] += 1

    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    summary = {
        "pilot_id": protocol["pilot_id"],
        "protocol_sha256": protocol_sha256(),
        "decisions_sha256": decisions_sha,
        "calibration_npz_sha256": cal_sha,
        "source_hashes": source_hashes,
        "engine_provenance": {k: v for k, v in prov.items() if k != "engine_dir"},
        "totals": totals,
        "by_condition": by_condition,
        "planner_skill_counts": dict(skill_counts),
        "planner_checkpoint_counts": dict(checkpoint_counts),
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True, allow_nan=False) + "\n")
    (out_dir / "paired_results.json").write_text(
        json.dumps(
            {"summary": summary, "pairs": paired_rows},
            indent=2,
            sort_keys=True,
            allow_nan=False,
        )
        + "\n"
    )

    # Export heldout decision trace with explicit allow_for_training=False!
    planner_episodes = [
        {
            "case_id": row["case_id"],
            "seed": row["seed"],
            "room": row["room"],
            "condition": row["condition"],
            **row["arms"]["gemini_phase_planner"],
        }
        for row in paired_rows
    ]
    eval_records = build_decision_records(
        planner_episodes,
        split="heldout_eval",
        allow_for_training=False,
        heldout_parent_ids=protocol["heldout_eval"]["parents"].keys(),
        protocol_sha256=protocol_sha256(),
        decisions_sha256=decisions_sha,
    )
    trace_sha = write_jsonl(eval_records, out_dir / "eval_decision_trace.jsonl")
    print(f"WROTE summary.json, paired_results.json, eval_decision_trace.jsonl ({len(eval_records)} records, sha={trace_sha})")
    print(json.dumps(totals, indent=2))
    return 0


def phase_export_distill(args: argparse.Namespace, protocol: dict[str, Any]) -> int:
    """Execute the frozen blind decisions on the disjoint distill_train parents and export JSONL."""
    assert_disjoint_parents(
        protocol["distill_train"]["parents"].keys(),
        protocol["heldout_eval"]["parents"].keys(),
    )
    os.environ["RC_WEIGHTS_DIR"] = str(args.weights.resolve())
    os.environ["RC_SAFETY_STOP"] = "measure"
    eng = engine.load(args.engine)
    assert engine.provenance(eng)["bundle_published_from"] == protocol["pack_published_from"]

    decisions_path = args.decisions.resolve()
    decisions_sha = sha256_text(decisions_path.read_text())
    sources = materialize_sources(args.work_dir, protocol)
    cases = blind_case_mapping(protocol, "distill_train")
    packets_dir = args.work_dir / "packets_distill_train"

    executed = []
    for item in cases:
        env_overrides = {
            "RC_PLANNER_CASE_ID": item["case_id"],
            "RC_PLANNER_DECISIONS_FILE": str(decisions_path),
            "RC_PLANNER_PACKETS_DIR": str(packets_dir),
        }
        with policy_endpoint(sources["gemini_phase_planner"], env_overrides) as (policy, client, load_s):
            row = run_episode(
                eng,
                client,
                policy,
                case_id=item["case_id"],
                seed=item["seed"],
                room=item["room"],
                condition=item["condition"],
                stop_on_pending=False,
            )
        row["load_s"] = round(load_s, 4)
        executed.append(row)
        print(
            f"  [distill_train] {item['case_id']} seed={item['seed']} cond={item['condition']:20s} "
            f"end={row['end']:10s} score={row['score']:6.2f} skill={row.get('final_planner_skill')}",
            flush=True,
        )

    records = build_decision_records(
        executed,
        split="distill_train",
        allow_for_training=True,
        heldout_parent_ids=protocol["heldout_eval"]["parents"].keys(),
        protocol_sha256=protocol_sha256(),
        decisions_sha256=decisions_sha,
    )
    out_dir = args.out_dir.resolve()
    out_path = out_dir / "distill_train_decisions.jsonl"
    out_sha = write_jsonl(records, out_path)
    manifest = {
        "split": "distill_train",
        "allow_for_training": True,
        "parent_ids": sorted({r["parent_id"] for r in records}),
        "heldout_parent_ids_excluded": sorted(
            f"bolt_to_tray:{s}" for s in protocol["heldout_eval"]["parents"]
        ),
        "episode_count": len(executed),
        "decision_record_count": len(records),
        "verified_for_distillation_count": sum(int(r["verified_for_distillation"]) for r in records),
        "jsonl_sha256": out_sha,
        "decisions_sha256": decisions_sha,
        "protocol_sha256": protocol_sha256(),
    }
    (out_dir / "distill_train_manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True, allow_nan=False) + "\n"
    )
    print(f"EXPORTED {len(records)} disjoint student distillation records to {out_path} (sha={out_sha})")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--phase",
        choices=("planner", "evaluate", "distill-planner", "distill-export"),
        required=True,
    )
    parser.add_argument("--engine", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--work-dir", type=Path, required=True)
    parser.add_argument("--decisions", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, default=Path(__file__).resolve().parent / "evidence")
    args = parser.parse_args()
    cv2.setNumThreads(1)
    protocol = load_protocol()

    if args.phase == "planner":
        return phase_planner(args, protocol, "heldout_eval")
    if args.phase == "evaluate":
        return phase_evaluate(args, protocol)
    if args.phase == "distill-planner":
        return phase_planner(args, protocol, "distill_train")
    if args.phase == "distill-export":
        return phase_export_distill(args, protocol)
    raise ValueError(args.phase)


if __name__ == "__main__":
    raise SystemExit(main())
