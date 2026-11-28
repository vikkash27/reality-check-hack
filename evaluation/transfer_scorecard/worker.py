"""One evaluator-owned native episode with the supplied runner and policy SDK."""

from contextlib import contextmanager
from dataclasses import asdict
import base64
import gzip
import hashlib
import json
import os
from pathlib import Path
import platform
import signal
import subprocess
import sys
import tempfile
import threading
import time


def encoded(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def fingerprint(value):
    return hashlib.sha256(encoded(value)).hexdigest()


def engine_imports(pack):
    sys.path[:0] = [str(pack / part) for part in ("engine", "runner", "checks/rc_checks")]


def serve_policy(participant, sdk, weights, output):
    sys.path[:0] = [str(sdk), str(participant)]
    os.environ["RC_WEIGHTS_DIR"] = str(weights)
    import cv2
    from rc_sdk.contract import check_manifest_schema
    from rc_sdk.server import PolicyServer, import_policy

    cv2.setNumThreads(1)
    manifest = json.loads((participant / "manifest.json").read_text())
    check_manifest_schema(manifest)
    policy = import_policy(manifest["entry_point"])

    class LoopbackServer(PolicyServer):
        def server_bind(self):
            self.server_address = ("127.0.0.1", 0)
            super().server_bind()

    def diagnostics(*_):
        try:
            state = policy.diagnostics()
            payload = json.dumps(state, allow_nan=False, default=str)
        except (AttributeError, TypeError, ValueError) as exc:
            payload = json.dumps({"error": str(exc)})
        (output / "diagnostics.json").write_text(payload)

    signal.signal(signal.SIGUSR1, diagnostics)
    with LoopbackServer(0, policy) as server:
        server.start_load()
        (output / "port").write_text(str(server.server_address[1]))
        server.serve_forever()


@contextmanager
def policy_server(participant, pack, weights, folder):
    policy_home = folder / "participant"
    policy_home.mkdir()
    identity = {}
    if sys.platform == "linux" and os.getuid() == 0:
        folder.chmod(0o711)
        os.chown(policy_home, 10001, 10001)
        identity = {"user": 10001, "group": 10001, "extra_groups": []}
    command = [sys.executable, str(Path(__file__).resolve()), "--policy",
               str(participant), str(pack / "starter/rc_sdk"), str(weights), str(policy_home)]
    allowed = {key: value for key, value in os.environ.items()
               if key in {"PATH", "LANG", "LC_ALL", "LD_LIBRARY_PATH"}}
    environment = {**allowed, "HOME": str(policy_home), "TMPDIR": str(policy_home),
                   "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1", "PYTHONDONTWRITEBYTECODE": "1",
                   "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1"}
    if sys.platform == "darwin" and (deps := os.environ.get("RC_TRANSFER_NATIVE_POLICY_DEPS")):
        environment["PYTHONPATH"] = deps
    with (folder / "policy.log").open("w") as log, subprocess.Popen(
        command, cwd=policy_home, env=environment, stdout=log, stderr=subprocess.STDOUT, **identity,
    ) as child:
        try:
            port_file = policy_home / "port"
            deadline = time.monotonic() + 30
            while time.monotonic() < deadline and child.poll() is None:
                if port_file.is_file() and (port := port_file.read_text()):
                    yield child, f"http://127.0.0.1:{int(port)}", policy_home
                    return
                time.sleep(0.05)
            raise RuntimeError((folder / "policy.log").read_text()[-5000:] or "Policy server did not start.")
        finally:
            if child.poll() is None:
                child.terminate()


def make_environment(case, authored):
    from rc_engine.tasks import builtin_catalog
    from rc_engine.tasks.tabletop import TableTask, TabletopEnv

    if authored:
        return TabletopEnv(TableTask.from_json(authored))
    return builtin_catalog().make(case["task"])


def reset_identity(response):
    obs = response["observation"]
    roles = ("wrist", "left", "right")
    state = response["simulator_state"]
    return {
        "physics_sha256": fingerprint(state),
        "observation_sha256": fingerprint(obs),
        "wire_id": obs["task_id"],
        "cameras": {
            key: {camera: hashlib.sha256(base64.b64decode(obs[key][camera])).hexdigest() for camera in roles}
            for key in ("images", "goal")
        },
    }


def diagnostics(child, path):
    if child.poll() is not None:
        return {}
    child.send_signal(signal.SIGUSR1)
    for _ in range(25):
        if path.is_file() and (content := path.read_text()):
            try:
                return json.loads(content)
            except json.JSONDecodeError:
                pass
        time.sleep(0.02)
    return {}


def audit_journal(path):
    from rc_engine.arm_limits import over_limit

    first_notice = None
    enforced = None
    end = {}
    motion_steps = 0
    distinct_grip = set()
    with path.open() as stream:
        for line in stream:
            row = json.loads(line)
            if row["type"] == "engine_response":
                response = row["response"]
                info = response.get("info", {})
                if first_notice is None and (limit := over_limit(info.get("safety_peaks", {}))):
                    first_notice = {"limit": limit[0], "value": limit[1], "step": response["step"]}
                enforced = info.get("protective_stop") or enforced
            elif row["type"] == "step":
                action = row["action"]
                actions = action["actions"] if action["type"] == "action_chunk" else [action]
                for substep in actions[:row["applied"]]:
                    motion_steps += any(abs(value) > 1e-10 for value in substep["values"])
                    distinct_grip.add(round(substep["gripper"], 7))
            elif row["type"] == "episode_end":
                end = row
    return {
        "first_dynamic_force_notice": first_notice,
        "counterfactual_dynamic_stop": first_notice,
        "enforced_protective_stop": enforced,
        "arm_motion_steps": motion_steps,
        "distinct_gripper_commands": len(distinct_grip),
        "episode_wall_s": end["wall_seconds"],
        "simulated_s": end["action_seconds"],
    }


def run_case(case, authored, pack, participant, weights, protocol, *, image_every=48):
    os.environ["RC_SAFETY_STOP"] = "measure"
    engine_imports(pack)
    from rc_engine.server import EngineServer
    from rc_runner.engine_client import EngineClient
    from rc_runner.episode import EpisodeSettings, run_episode
    from rc_runner.journal import JournalWriter
    from rc_runner.policy_client import PolicyClient
    from rc_runner.practice import report, startup_and_warmup, wait_for_engine

    active_start = time.time()
    task_id, seed = case["task"], case["seed"]
    room = {"profile": protocol["profile"], "room": case["room"]}
    options = {"task_id": task_id, "seed": seed, "options": room,
               "camera_configuration": protocol["camera_configuration"], "max_steps": protocol["max_steps"]}
    with tempfile.TemporaryDirectory(prefix="rc-transfer-eval-") as temporary:
        folder = Path(temporary)
        evidence = folder / "evidence"
        evidence.mkdir(mode=0o700)
        engine_server = EngineServer(("127.0.0.1", 0), [task_id], 90, lambda _: make_environment(case, authored))

        def serve_engine():
            try:
                engine_server.serve_forever(poll_interval=0.02)
            finally:
                engine_server.server_close()

        engine_thread = threading.Thread(target=serve_engine)
        engine_thread.start()
        engine_url = f"http://127.0.0.1:{engine_server.server_port}"
        try:
            with policy_server(participant, pack, weights, folder) as (child, url, policy_home):
                engine = EngineClient(engine_url)
                policy = PolicyClient(url, act_timeout=10, connect_timeout=5, retries=0)
                try:
                    wait_for_engine(engine, 40, engine_url)
                    schema, tasks = engine.tasks()
                    task, = tasks
                    startup = startup_and_warmup(engine, policy, task_id=task_id, acts=3,
                                                 ready_timeout=45, alive=lambda: child.poll() is None)
                    original_reset = engine.reset
                    reference = reset_identity(original_reset(task_id, seed, **{k: v for k, v in options.items()
                                                                               if k not in ("task_id", "seed")}))

                    def checked_reset(*args, **kwargs):
                        response = original_reset(*args, **kwargs)
                        if reset_identity(response) != reference:
                            raise RuntimeError("Matched reset identity changed between reset and scored episode.")
                        return response

                    engine.reset = checked_reset
                    next_notice = 300

                    def progress(step):
                        nonlocal next_notice
                        if step >= next_notice:
                            print(f"Case {case['ordinal']:02} reached step {step} "
                                  f"after {time.time() - active_start:.1f} s", flush=True)
                            next_notice += 300

                    filename = f"episode-{case['ordinal']}.jsonl"
                    path = evidence / filename
                    journal = JournalWriter(path)
                    try:
                        result = run_episode(
                            engine=engine, policy=policy, task=task, label=task_id, seed=seed,
                            ordinal=case["ordinal"], journal=journal, journal_file=filename,
                            settings=EpisodeSettings(judged=True, episode_timeout=protocol["act_budget_s"],
                                                     max_steps=protocol["max_steps"], step_limit_seconds=60,
                                                     camera_configuration=protocol["camera_configuration"],
                                                     journal_image_every=image_every),
                            schema_version=schema, episode_options=room, episodes_total=24, on_step=progress,
                        )
                    finally:
                        journal.close()
                    trace = diagnostics(child, policy_home / "diagnostics.json")
                    metrics = audit_journal(path)
                    breakdown = report({"scorer": "engine-v2", "total": result.score, "breakdown": {}},
                                       [result], startup)["episodes"][0]
                    row = {**case, **breakdown, **metrics, "startup": startup, "diagnostics": trace,
                           "terminal": result.end_reason or result.failure_code or ("done" if result.success else "step_limit"),
                           "initial_physics_sha256": reference["physics_sha256"],
                           "initial_observation_sha256": reference["observation_sha256"],
                           "reset_cameras_sha256": reference["cameras"], "wire_id": reference["wire_id"],
                           "state_chain_sha256": result.digest}
                    data = gzip.compress(path.read_bytes(), compresslevel=2)
                    print(f"Case {case['ordinal']:02} finished {row['steps']} steps with {row['score']} points",
                          flush=True)
                    scorer_result = asdict(result)
                    scorer_result.pop("substep_hashes")
                    return {
                        "row": row, "scorer_result": scorer_result, "journal_gz": data,
                        "journal_sha256": hashlib.sha256(data).hexdigest(),
                        "runtime": {"started": active_start, "finished": time.time(),
                                    "worker_id": os.environ.get("MODAL_TASK_ID"), "architecture": platform.machine(),
                                    "engine": engine.readyz()["build"], "policy_uid": 10001 if os.getuid() == 0 else os.getuid()},
                    }
                finally:
                    engine.close()
                    policy.close()
        finally:
            engine_server.shutdown()
            engine_thread.join()


if __name__ == "__main__" and len(sys.argv) == 6 and sys.argv[1] == "--policy":
    serve_policy(*(Path(value) for value in sys.argv[2:]))
