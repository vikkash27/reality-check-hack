"""Run on the pinned Linux image. Engine and participant use separate interpreters."""
from contextlib import ExitStack
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import threading
import time
import urllib.request

sys.path.insert(0, "/pilot")
from worker import ENGINE_PATH, POLICY_PYTHON, SCRATCH, gpu_query, sample_memory, service, wait_ready


def digest(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def exercise():
    import numpy as np
    from training.nut_perception.scenes import engine, environment, room
    eng = engine.load("/pilot/engine")
    panel = [(98173044, 24), (98173045, 24), (98173044, 36)]
    if os.environ.get("RC_PROBE_PANEL") == "replicate":
        panel = [(seed,size) for seed in range(98178000,98178016) for size in (24,36)]
    for seed, size in panel:
        env = environment(eng, seed, size)
        try:
            env.configure_episode("three_view", 1200, None)
            env.render = True
            raw = env.reset(seed, options={"profile": "public", "room": room(seed)})
            assert env.enforce_safety_stop and env._room_switch.shown == room(seed)
            initial = env.state_hash()
            episode_id = os.urandom(10).hex()
            stream = hashlib.sha256()
            calls = elapsed = 0
            while True:
                step = env.step_count
                packet = eng.schema.encode_obs(env.spec, step, raw, 90)
                packet.update(episode_id=episode_id, task_id="1")
                if step == 0:
                    reset = digest([packet[k] for k in ("images", "goal", "proprio")])
                start = time.monotonic()
                req = urllib.request.Request("http://127.0.0.1:8080/act",
                          data=json.dumps(packet).encode(), headers={"Content-Type":"application/json"})
                with urllib.request.urlopen(req, timeout=60-elapsed) as reply:
                    assert reply.headers["X-RC-Episode-Id"] == episode_id
                    assert int(reply.headers["X-RC-Step"]) == step
                    response = json.load(reply)
                elapsed += time.monotonic() - start
                assert elapsed < 60 and response["episode_id"] == episode_id and response["step"] == step
                calls += 1
                actions = eng.schema.parse_action(response["action"])
                for i, action in enumerate(actions):
                    env.render = i == len(actions)-1
                    before = env.target.copy()
                    result = env.step(action)
                    stream.update(np.asarray([*(env.target-before), action.gripper], dtype="<f8").tobytes())
                    if result.done:
                        break
                if result.done:
                    break
                raw = result.obs
            print("HTTP", json.dumps(dict(seed=seed, size=size, state=initial, reset=reset,
                  applied=stream.hexdigest(), success=result.success, score=result.score,
                  stop=env.protective_stop, steps=env.step_count, calls=calls, elapsed_s=elapsed)), flush=True)
        finally:
            env.close()


def main():
    source = Path("/submission")
    identity = {str(f.relative_to(source)): hashlib.sha256(f.read_bytes()).hexdigest()
                for f in source.rglob("*") if f.is_file()}
    print("SOURCE", digest(identity), flush=True)
    SCRATCH.mkdir(exist_ok=True)
    SCRATCH.chmod(0o1777)
    (SCRATCH/"nvidia-egl.json").write_text(json.dumps({
        "file_format_version": "1.0.0", "ICD": {"library_path": "libEGL_nvidia.so.0"}}))
    e = dict(os.environ, HOME="/scratch", TMPDIR="/scratch", PYTHONDONTWRITEBYTECODE="1")
    uid = dict(user=10001, group=10001, extra_groups=[])
    c = subprocess.run([POLICY_PYTHON, "-I", "scripts/selftest.py", "--weights", "/weights"],
                       cwd=source, env=e, **uid, capture_output=True, text=True, timeout=120)
    print(c.stdout, c.stderr, flush=True)
    assert c.returncode == 0 and c.stdout.rstrip().endswith("ALL PASS")
    print("DEVICE", gpu_query("name,driver_version"), flush=True)
    for name in ("tmp", "home", "hf", "xdg", "pycache", "cuda"):
        (SCRATCH / name).mkdir(exist_ok=True)
    for path in (SCRATCH, *SCRATCH.rglob("*")):
        os.chown(path, 10001, 10001, follow_symlinks=False)
    stop = threading.Event()
    peaks = {}
    monitor = threading.Thread(target=sample_memory, args=(stop, peaks, True), daemon=True)
    monitor.start()
    try:
        with ExitStack() as stack:
            p = service(stack, "policy", [POLICY_PYTHON, "-I", "-m", "rc_runtime"],
                        e, cwd=source, **uid)
            print("READY", wait_ready(8080,p), flush=True)
            subprocess.run([sys.executable, __file__, "exercise"], check=True,
                           env=dict(os.environ, PYTHONPATH="/eval:"+ENGINE_PATH, RC_SAFETY_STOP="enforce"))
    finally:
        stop.set()
        monitor.join()
        print("PEAKS", json.dumps(peaks), flush=True)
        print((SCRATCH/"policy.log").read_text()[-1200:], flush=True)


if __name__ == "__main__":
    exercise() if sys.argv[1:] else main()
