"""Audit an exported SmolVLA with the organiser's self-test and full loopback HTTP requests.

The 1,200-step timing workload repeats a pinned seed-0 observation. Its step index
advances by the returned chunk length. Physical trials are scored separately.
The explicit --local-sdk mode supports only the organiser's example policy.
"""
import argparse
import base64
from hashlib import sha256
import http.client
import json
import math
import os
from pathlib import Path
import platform
import statistics
import subprocess
import sys
import time

VIEWS = ("wrist", "left", "right")
PACK = "60b22acaa2deda6b93b18d8af04e178f62a7c561"
IMAGE = "ghcr.io/lucasucal/rc-policy@sha256:35798e9e7beb1bad67e375b3b8b6ad4173672dd4bd72c33e182bfba9ea3850f4"
# Digest of the sorted 19 blob hashes in the verified public stage inventory.
PUBLIC_HASHES_SHA = "545d0e55d29f45aae5ffefe3800eec07ed132d190b0756c08fde9415749dc13a"
PUBLIC_FILES = {
    "base": ("README.md", "config.json", "model.safetensors", "policy_postprocessor.json",
             "policy_postprocessor_step_0_unnormalizer_processor.safetensors", "policy_preprocessor.json",
             "policy_preprocessor_step_5_normalizer_processor.safetensors"),
    "processor": ("README.md", "added_tokens.json", "chat_template.json", "config.json", "generation_config.json",
                  "merges.txt", "preprocessor_config.json", "processor_config.json", "special_tokens_map.json",
                  "tokenizer.json", "tokenizer_config.json", "vocab.json"),
}
SCRIPT_HASHES = {
    "selftest.py": "e079a54c1a25707cb2e4fa2048993d96959e63f47fdc3393adc4ff280785a906",
    "make_example_weights.py": "4e45a043fb78e6bb1302d71a9a1c7b26cdc467b8d9a45a5abc85a00182d7623d",
    "sample_obs/goal-left.jpg": "6915bee35f75c52420e990ea6dd2538ee181cff0b3138f098e0dede1e6dfeddb",
    "sample_obs/goal-right.jpg": "44729477003dd00937388227a069c17528c23a03c814d12ea02be9049488d540",
    "sample_obs/goal-wrist.jpg": "0d4b61d071014db87680920766303fc55a9e6bc32fd71c295a7ca8d66bf87518",
    "sample_obs/left.jpg": "01ce1527c5614c943ee4ecafe782c14ba3350689479f11f32a2d3896951cfba2",
    "sample_obs/right.jpg": "fe0fda38b20502cc0191b6c18a47f5a2d5f72bbf72e9451ee8e4400fee143376",
    "sample_obs/wrist.jpg": "5d3dc7a3d2d11a9e8c94e740dd59a99edcedfdb2a3b8200a22db6e343f9f5217",
}


def digest(path):
    h = sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def sample(path):
    def photos(prefix):
        return {v: base64.b64encode((path / f"{prefix}{v}.jpg").read_bytes()).decode() for v in VIEWS}

    return {
        "schema_version": 3, "episode_id": "latency", "step": 0, "task_id": "bolt_to_tray",
        "instruction": "Move the bolt to the tray.", "images": photos(""), "goal": photos("goal-"),
        "proprio": {"joint_pos": [-2.932028, -1.278959, -2.076159, -1.365526, 1.570474, .615173307],
                   "joint_vel": [0.] * 6, "gripper": .9968, "ee_pos": [.5254, -.0664, .3974],
                   "ee_quat": [-.00399741, .00645401, .99997064, -.0010422]},
    }


def request(port, path, obs=None, timeout=65):
    """New socket per request; time includes connect, JSON, transport and response decode."""
    start = time.perf_counter()
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=timeout)
    try:
        payload = json.dumps(obs).encode() if obs is not None else None
        conn.request("POST" if obs is not None else "GET", path, payload, {"Content-Type": "application/json"})
        response = conn.getresponse()
        body = json.loads(response.read())
        headers = {k.lower(): v for k, v in response.getheaders()}
        if response.status != 200:
            raise RuntimeError(f"{path} HTTP {response.status}: {body}")
    finally:
        conn.close()
    return body, headers, time.perf_counter() - start


def action(port, obs):
    body, headers, seconds = request(port, "/act", obs)
    if (body["episode_id"], body["step"]) != (obs["episode_id"], obs["step"]) or (
        headers.get("x-rc-episode-id"), headers.get("x-rc-step")
    ) != (obs["episode_id"], str(obs["step"])):
        raise ValueError("HTTP or JSON response identifier mismatch")
    a = body["action"]
    if a["type"] == "action_chunk":
        rows = a["actions"]
        length = a.get("chunk_len", len(rows))
        if (type(length) is not int or not isinstance(rows, list) or not 1 <= len(rows) <= 16
                or length != len(rows) or set(a) - {"type", "actions", "chunk_len"}):
            raise ValueError("Invalid chunk envelope")
    else:
        rows = [a]
    commands = []
    for row in rows:
        if set(row) != {"type", "values", "gripper"} or row["type"] != "joint_delta" or len(row["values"]) != 6:
            raise ValueError("Invalid joint_delta row")
        values = [*row["values"], row["gripper"]]
        if any(type(x) not in (float, int) or not math.isfinite(x) for x in values):
            raise ValueError("Non-finite or non-numeric motor command")
        if any(abs(x) > .05 + 1e-9 for x in values[:6]) or not 0 <= values[6] <= 1:
            raise ValueError("Out-of-contract motor command")
        commands.append(values)
    return {"step": obs["step"], "seconds": seconds, "commands": commands}


def wait_ready(proc, port, started, result):
    while time.perf_counter() - started < 1800:
        if proc.poll() is not None:
            raise RuntimeError(f"Server exited with code {proc.returncode}")
        try:
            if "liveness_seconds" not in result:
                request(port, "/healthz", timeout=1)
                result["liveness_seconds"] = time.perf_counter() - started
            ready, _, _ = request(port, "/readyz", timeout=1)
        except (ConnectionError, TimeoutError):
            time.sleep(.1)
            continue
        if ready.get("error"):
            raise RuntimeError(f"Readiness reported {ready}")
        if ready.get("ready") is True:
            if ready.get("contract") != "v0" or ready.get("schema_version") != 3:
                raise ValueError("Readiness contract/schema mismatch")
            result["ready_seconds"] = time.perf_counter() - started
            return
        time.sleep(.1)
    raise TimeoutError("Server exceeded 1,800 s readiness deadline")


def time_calls(port, obs, steps, result):
    calls = result["timing_calls"] = []
    step = 0
    while step < steps:
        call = action(port, dict(obs, step=step))
        calls.append(call)
        step += len(call["commands"])
    timings = [c["seconds"] for c in calls]
    warm = timings[1:]
    result["timing"] = {
        "requested_control_steps": steps, "calls": len(calls), "cold_first_act_seconds": timings[0],
        "warm_sum_seconds": sum(warm), "warm_p50_seconds": statistics.median(warm) if warm else None,
        "warm_p95_seconds": sorted(warm)[math.ceil(.95 * len(warm)) - 1] if warm else None,
        "cumulative_http_seconds": sum(timings), "budget_seconds": 60,
        "full_horizon_within_budget": sum(timings) <= 60 if steps == 1200 else None,
        "input_trace": "Repeated native bolt seed-0 observation, no simulator stepping",
    }


def sensitivity(port, obs):
    # All independent test episodes start at step zero. Identical fixed diffusion noise
    # is part of the model. The second unchanged input measures repeatability.
    outputs = {}
    for name in ("reference", "repeat", "goal_only", "text_only", "both"):
        payload = dict(obs, episode_id=f"smol-{name}")
        if name in ("goal_only", "both"):
            payload["goal"] = obs["images"]
        if name in ("text_only", "both"):
            payload["instruction"] = "Keep the bolt in its starting position."
        outputs[name] = action(port, payload)
    reference = outputs["reference"]["commands"]
    deltas = {}
    for name, call in outputs.items():
        if len(call["commands"]) != len(reference):
            raise ValueError("Fixed-state comparison produced unequal chunk lengths")
        diff = [[v - r for v, r in zip(row, expected)] for row, expected in zip(call["commands"], reference)]
        deltas[name] = {"first_signed": diff[0], "max_absolute": [max(map(abs, col)) for col in zip(*diff)]}
    return {"outputs": outputs, "delta_vs_reference": deltas,
            "baseline_repeat_identical": outputs["repeat"]["commands"] == reference,
            "goal_change": "Starting-scene RGB from the same three cameras becomes goal",
            "text_change": "Keep the bolt in its starting position."}


def audit(args, result):
    root, weights, out = args.submission.resolve(), args.weights.resolve(), args.out.resolve()
    scripts = root / "scripts"
    for name, expected in SCRIPT_HASHES.items():
        if digest(scripts / name) != expected:
            raise ValueError(f"Organiser file checksum mismatch: {name}")
    result.update(pack_revision=PACK, official_files=SCRIPT_HASHES, script_sha256=digest(Path(__file__)),
                  mode="local_sdk_example" if args.local_sdk else "v13_tuned", expected_image=IMAGE,
                  submission_manifest_sha256=digest(root / "manifest.json"))
    entry = json.loads((root / "manifest.json").read_text())["entry_point"]
    env = dict(os.environ, RC_WEIGHTS_DIR=str(weights), RC_SCRATCH=str(out), TMPDIR=str(out),
               HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", PYTHONDONTWRITEBYTECODE="1")
    if args.local_sdk:
        if entry != "policy.example:ExamplePolicy":
            raise ValueError("Local SDK mode supports the organiser example only")
        env.update(RC_SDK_DIR=str(args.local_sdk.resolve()), PYTHONPATH=os.pathsep.join((str(args.local_sdk.resolve()), str(root))))
        server = [sys.executable, "-m", "rc_sdk", "--manifest", str(root / "manifest.json")]
        result["example_weights_sha256"] = digest(weights / "model.safetensors")
    else:
        if entry != "training.pure_vla.smol.participant:SmolParticipant":
            raise ValueError("Incorrect SmolVLA participant entry point")
        metadata = json.loads((weights / "adapter.json").read_text())
        if metadata["file"] != "tuned.safetensors" or not args.tuned_sha or metadata["sha256"] != args.tuned_sha:
            raise ValueError("Tuned adapter must match the independently supplied checkpoint hash")
        if digest(weights / metadata["file"]) != args.tuned_sha:
            raise ValueError("Tuned weight file checksum mismatch")
        result.update(tuned_sha256=args.tuned_sha, adapter_sha256=digest(weights / "adapter.json"))
        if (root / "rc_sdk").exists() or os.getuid() != 10001 or platform.machine() != "x86_64":
            raise ValueError("Judged mode requires amd64 UID 10001 and externally installed SDK")
        env.pop("RC_SDK_DIR", None)
        env.pop("PYTHONPATH", None)
        gpu = subprocess.check_output(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"], text=True).strip()
        if "RTX PRO 6000" not in gpu:
            raise ValueError(f"Unexpected GPU: {gpu}")
        result.update(gpu=gpu, source={str(p.relative_to(root)): digest(p) for p in sorted(root.rglob("*.py"))
                                      if "scripts" not in p.relative_to(root).parts})
        server = [sys.executable, "-I", "-m", "rc_runtime", "--submission", str(root)]
        server.extend(["--host", "127.0.0.1"])
    obs = sample(scripts / "sample_obs")
    result["cold_scope"] = "Fresh server process and first inference; worker, driver and filesystem caches may be warm"
    with (out / "server.log").open("w") as log:
        started = time.perf_counter()
        proc = subprocess.Popen([*server, "--port", str(args.port)], env=env, cwd=out, stdout=log, stderr=subprocess.STDOUT)
        try:
            wait_ready(proc, args.port, started, result)
            time_calls(args.port, obs, args.steps, result)
            result["sensitivity"] = sensitivity(args.port, obs)
        finally:
            if proc.poll() is None:
                proc.terminate()
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
    if not args.local_sdk:
        with (out / "runtime-selfcheck.log").open("w") as log:
            subprocess.run([sys.executable, "-I", "-m", "rc_runtime", "--selfcheck", "--submission", str(root)],
                           env=env, cwd=out, stdout=log, stderr=subprocess.STDOUT, check=True, timeout=1800)
        result["runtime_selfcheck_pass"] = True
        public_hashes = {f"{folder}/{file}": digest(weights / folder / file)
                         for folder, files in PUBLIC_FILES.items() for file in files}
        result["public_file_hashes"] = public_hashes
        if sha256(json.dumps(public_hashes, sort_keys=True, separators=(",", ":")).encode()).hexdigest() != PUBLIC_HASHES_SHA:
            raise ValueError("Public base or processor differs from pinned training snapshot")
    testlog = out / "official-selftest.log"
    with testlog.open("w") as log:
        subprocess.run([sys.executable, "-I", str(scripts / "selftest.py"), "--weights", str(weights)],
                       env=env, cwd=out, stdout=log, stderr=subprocess.STDOUT, check=True, timeout=2100)
    if "ALL PASS" not in testlog.read_text().splitlines():
        raise RuntimeError("Official self-test did not return ALL PASS")
    result["official_selftest_all_pass"] = True
    result["health_within_5s"] = result["liveness_seconds"] <= 5
    result["status"] = "completed"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("submission", "weights", "out"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--tuned-sha")
    parser.add_argument("--port", type=int, default=18857)
    parser.add_argument("--steps", type=int, default=1200)
    parser.add_argument("--local-sdk", type=Path, help="Local plumbing smoke on organiser example only")
    args = parser.parse_args()
    if not 1 <= args.steps <= 1200:
        parser.error("--steps must be between 1 and 1200")
    args.out.mkdir(parents=True, exist_ok=False)
    result = {"status": "failed"}
    try:
        audit(args, result)
    except Exception as exc:
        result["error"] = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        (args.out / "result.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
