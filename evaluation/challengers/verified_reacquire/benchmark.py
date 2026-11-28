"""Paired participant-engine trials. Interventions and physical labels live only here."""

import argparse
import base64
from collections import Counter
from contextlib import contextmanager
from dataclasses import replace
from hashlib import sha256
from http.client import HTTPConnection
import json
import os
from pathlib import Path
import sys
from threading import Thread
from time import perf_counter

import cv2
import numpy as np

from data_pipeline.sim import engine
from rc_sdk.server import PolicyServer, import_policy

# Two new lying-bolt parents selected by the published pose schedule and one new washer.
# 861400 is development data and reported separately.
PARENTS = {
    861400: "office",
    934216: "workshop",
    934218: "industrial_bay",
    934217: "office",
    831521: None,
    # Untouched until after the executable was committed as c0e6445.
    935604: "real_cell",
    935606: "workshop",
}
CONDITIONS = ("clean", "miss", "ambiguous")


def digest(data):
    return sha256(data).hexdigest()


@contextmanager
def endpoint(source):
    entry = json.loads((source / "manifest.json").read_text())["entry_point"]
    policy = import_policy(entry)
    server = PolicyServer(0, policy)
    start = perf_counter()
    server.start_load()
    server._load_thread.join(60)
    if not server.ready.is_set():
        raise RuntimeError("policy failed readiness") from server.load_error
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


def request(client, packet, remaining):
    start = perf_counter()
    client.timeout = remaining
    client.request(
        "POST", "/act", json.dumps(packet), {"Content-Type": "application/json"}
    )
    response = client.getresponse()
    body = json.loads(response.read())
    assert response.status == 200, body
    assert (
        response.getheader("X-RC-Episode-Id")
        == body["episode_id"]
        == packet["episode_id"]
    )
    assert int(response.getheader("X-RC-Step")) == body["step"] == packet["step"]
    return body["action"], perf_counter() - start


def trial(eng, env, client, policy, seed, condition):
    env.render = True
    env.configure_episode("three_view", 1200, None)
    options = {"profile": "public"}
    if PARENTS[seed]:
        options["room"] = PARENTS[seed]
    raw = env.reset(seed, options=options)
    target = env.task.goals[0].part
    if condition == "seated":
        # Control with the target already placed. The policy receives its normal wire images.
        env.goal_scene(env.data)
        eng.mujoco.mj_forward(env.model, env.data)
        env._settle(80)
        raw = env._obs()
        assert env.evaluate().success_now
    goals = {g.part for g in env.task.goals}
    names = [p.name for p in env.task.parts] + list(env.active_clutter)
    wrong = set(names) - goals
    met_streak = Counter()
    seated = {}
    placement = {}
    close_checks = []
    initial = {name: env.part_pose(name)[0] for name in names}
    max_move = dict.fromkeys(names, 0.0)
    contacts, lifts = Counter(), Counter()
    before_retry = None
    stage = "detect"
    stages = []
    first = {}
    action_hash = sha256()
    act_times = []
    injections, obscured = [], []
    ok, blank = cv2.imencode(".jpg", np.full((360, 640, 3), 82, np.uint8))
    assert ok
    grey = base64.b64encode(blank).decode()
    state_hash = env.state_hash()
    started = perf_counter()
    applied = sha256()
    while True:
        step = env.step_count
        packet = eng.schema.encode_obs(env.spec, step, raw, 90)
        # Use the same opaque identifiers in both arms and all conditions. A fresh
        # participant instance serves each trial, including the initial placement control.
        packet.update(episode_id="episode", task_id="tabletop")
        if condition == "ambiguous" and stage in {"lift", "high", "transfer"}:
            packet["images"] = dict(packet["images"], right=grey)
            obscured.append(step)
        if step == 0:
            pixels_hash = digest(
                "".join(
                    packet["images"][k] for k in ("left", "right", "wrist")
                ).encode()
            )
        request_start = perf_counter()
        try:
            response, elapsed = request(client, packet, 90 - sum(act_times))
        except TimeoutError:
            act_times.append(perf_counter() - request_start)
            end = "act_budget_exceeded"
            break
        act_times.append(elapsed)
        if sum(act_times) >= 90:
            end = "act_budget_exceeded"
            break
        action_hash.update(json.dumps(response, sort_keys=True).encode())
        stage = policy.diagnostics()["stage"]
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
                close_checks.append(
                    {
                        "step": step,
                        "nearest": nearest,
                        "xy_error_m": distances[nearest],
                        "near_wrong_part": nearest in wrong
                        and distances[nearest] < 0.04,
                    }
                )
            if stage == "retry" and before_retry is None:
                before_retry = {
                    "step": step,
                    "contacts": dict(contacts),
                    "contact_lift_m": dict(lifts),
                }
        commands = eng.schema.parse_action(response)
        for i, cmd in enumerate(commands):
            t = env.step_count
            # Reproduce the pilot's post-action-stage window. This modifies only
            # actuator delivery on the initial close and first 12 lift ticks.
            if condition in ("miss", "ambiguous") and (
                (stage in ("close", "head_close") and t < first[stage] + 30)
                or (stage in ("lift", "extract") and t < first[stage] + 12)
            ):
                cmd = replace(cmd, gripper=1.0)
                injections.append(t)
            applied.update(np.array([*cmd.values, cmd.gripper], dtype="<f8").tobytes())
            env.render = i == len(commands) - 1
            result = env.step(cmd)
            touching = env._contact_parts()
            for name in names:
                diff = env.part_pose(name)[0] - initial[name]
                max_move[name] = max(max_move[name], float(np.linalg.norm(diff)))
                if name in touching:
                    contacts[name] += 1
                    lifts[name] = max(lifts[name], float(diff[2]))
            for g in env.last_eval.goals:
                name = g.goal.part
                met_streak[name] = met_streak[name] + 1 if g.met else 0
                if met_streak[name] >= 6 and name not in seated:
                    seated[name] = env.part_pose(name)[0]
                    placement[name] = dict(
                        step=env.step_count, lost=False, max_drift_m=0.0
                    )
                if name in seated:
                    record = placement[name]
                    record["lost"] |= not g.met
                    drift = float(np.linalg.norm(env.part_pose(name)[0] - seated[name]))
                    record["max_drift_m"] = max(record["max_drift_m"], drift)
            if result.done:
                break
        if result.done:
            end = (
                "protective_stop"
                if env.protective_stop
                else "done"
                if result.success
                else "step_limit"
            )
            break
        raw = result.obs
    terminal = env.evaluate()
    if end == "act_budget_exceeded":
        result = env._result(raw, False, terminal)
    diag = policy.diagnostics() if stages else {}
    return dict(
        seed=seed,
        room=env.episode.room,
        condition=condition,
        target=target,
        instruction=packet["instruction"],
        initial_state=state_hash,
        initial_images=pixels_hash,
        elapsed_s=round(perf_counter() - started, 3),
        success=end == "done",
        end=end,
        score=float(result.score),
        steps=env.step_count,
        hold=env.hold,
        calls=len(act_times),
        http_total_s=round(sum(act_times), 4),
        http_p95_s=round(float(np.percentile(act_times, 95)), 4),
        protective_stop=env.protective_stop,
        safety_peaks=dict(env.safety_peaks),
        actions=action_hash.hexdigest(),
        applied_commands=applied.hexdigest(),
        stages=stages,
        attempts=len(close_checks),
        close_checks=close_checks,
        placement=placement,
        before_first_retry=before_retry,
        verification=diag.get("verification", []),
        contact_steps=dict(contacts),
        contact_lift_m=dict(lifts),
        max_displacement_m=max_move,
        wrong_parts_touched=sorted(set(contacts) & wrong),
        wrong_parts_moved=[n for n in names if n in wrong and max_move[n] > 0.01],
        violations=list(terminal.violations),
        injected_steps=injections,
        obscured_calls=obscured,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("engine", "source", "weights", "out"):
        parser.add_argument("--" + field, type=Path, required=True)
    parser.add_argument("--seeds", nargs="+", type=int, default=list(PARENTS))
    args = parser.parse_args()
    cv2.setNumThreads(1)
    sys.path.insert(0, str(args.source.resolve()))
    os.environ["RC_WEIGHTS_DIR"] = str(args.weights.resolve())
    os.environ["RC_SAFETY_STOP"] = "measure"
    eng = engine.load(args.engine)
    args.out.mkdir(parents=True, exist_ok=True)
    source_hash = digest(
        "".join(
            str(f.relative_to(args.source)) + digest(f.read_bytes())
            for f in sorted(args.source.rglob("*"))
            if f.suffix in (".json", ".py")
        ).encode()
    )
    for seed in args.seeds:
        conditions = list(CONDITIONS)
        if seed == 934217:
            conditions.append("seated")
        if seed == 831521:
            conditions = ["fixture"]
        for condition in conditions:
            env = eng.TabletopEnv(
                "bolt_and_nut_to_fixture" if condition == "fixture" else "bolt_to_tray"
            )
            try:
                with endpoint(args.source) as (policy, client, load_seconds):
                    row = trial(eng, env, client, policy, seed, condition)
                row.update(
                    load_s=round(load_seconds, 4),
                    engine=engine.provenance(eng),
                    source_hash=source_hash,
                    calibration=digest((args.weights / "calibration.npz").read_bytes()),
                )
                path = args.out / f"{seed}-{condition}.json"
                with path.open("x") as stream:
                    json.dump(row, stream, indent=2, allow_nan=False)
                    stream.write("\n")
                print(
                    seed, condition, row["end"], row["score"], row["steps"], flush=True
                )
            finally:
                env.close()


if __name__ == "__main__":
    main()
