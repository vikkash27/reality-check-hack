"""Time independent spawned competition engines with a fixed step and camera workload."""

import argparse
import base64
import hashlib
import io
import json
import multiprocessing as mp
import os
import resource
import statistics
import subprocess
import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path
from queue import Empty

ROOT = Path(__file__).resolve().parents[3]
SEEDS = (20040, 20041, 20042, 20043)
VIEWS = ("wrist", "left", "right")
STEPS = 24
TASK = "bolt_to_tray"


def capture(observation, digest):
    from PIL import Image

    views = observation["images"]
    if set(views) != set(VIEWS):
        raise ValueError("Expected all three current views")
    size = 0
    for camera in VIEWS:
        jpeg = base64.b64decode(views[camera], validate=True)
        with Image.open(io.BytesIO(jpeg)) as image:
            if image.format != "JPEG" or image.size != (640, 360) or image.mode != "RGB":
                raise ValueError("Unexpected camera encoding")
            image.load()
        digest.update(camera.encode() + len(jpeg).to_bytes(8, "big") + jpeg)
        size += len(jpeg)
    return size


def worker(seeds, barrier, output, engine_path):
    try:
        sys.path.insert(0, str(ROOT))
        from data_pipeline.sim import engine

        eng = engine.load(engine_path)
        env = eng.TabletopEnv(TASK)
        manager = eng.EpisodeManager({TASK: env}, 90)
        ready = time.monotonic()
        rows = []
        try:
            for seed in seeds:
                barrier.wait(timeout=35)
                reset_start = time.monotonic()
                state = manager.reset(
                    {
                        "task_id": TASK,
                        "seed": seed,
                        "camera_configuration": "three_view",
                        "max_steps": 1200,
                        "options": {"profile": "public"},
                    }
                )
                reset_hash = hashlib.sha256()
                _ = capture(state["observation"], reset_hash)
                reset_end = time.monotonic()
                barrier.wait(timeout=35)
                started = time.monotonic()
                motion, pictures = hashlib.sha256(), hashlib.sha256()
                total_bytes = applied = triplets = 0
                for step in range(STEPS):
                    sign = 1 if (step // 6) % 2 == 0 else -1
                    action = {
                        "type": "joint_delta",
                        "values": [0.002 * sign, 0, 0, 0, 0, 0.001 * sign],
                        "gripper": 1.0 if step < 12 else 0.6,
                    }
                    state = manager.step({"episode_id": state["episode_id"], "step": step, "action": action})
                    info = state["info"]
                    if state["done"] or state["step"] != step + 1 or info["applied"] != 1:
                        raise ValueError("Unexpected episode progression")
                    motion.update(bytes.fromhex(info["state_hash"]))
                    total_bytes += capture(state["observation"], pictures)
                    applied += info["applied"]
                    triplets += 1
                finished = time.monotonic()
                rows.append(
                    dict(
                        seed=seed,
                        reset_start=reset_start,
                        reset_end=reset_end,
                        started=started,
                        finished=finished,
                        env_steps=applied,
                        triplets=triplets,
                        jpeg_bytes=total_bytes,
                        reset_camera_sha256=reset_hash.hexdigest(),
                        camera_sha256=pictures.hexdigest(),
                        physics_sha256=motion.hexdigest(),
                    )
                )
        finally:
            env.close()
        output.put(
            dict(
                rows=rows,
                ready=ready,
                engine=engine.provenance(eng),
                rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                cpu_s=time.process_time(),
            )
        )
    except BaseException:
        barrier.abort()
        output.put({"error": traceback.format_exc()})
        raise


def timed_run(ctx, width, engine_path):
    output, barrier = ctx.Queue(), ctx.Barrier(width)
    started = time.monotonic()
    children = [
        ctx.Process(target=worker, args=(SEEDS[slot::width], barrier, output, engine_path))
        for slot in range(width)
    ]
    collected = []
    try:
        for child in children:
            child.start()
        for _ in children:
            try:
                result = output.get(timeout=max(0.1, 60 - (time.monotonic() - started)))
            except Empty as exc:
                raise TimeoutError("Stopped this trial at its 60 second wall limit") from exc
            if "error" in result:
                raise RuntimeError(result["error"])
            collected.append(result)
        for child in children:
            child.join(timeout=max(0.1, 60 - (time.monotonic() - started)))
            if child.exitcode != 0:
                raise RuntimeError(f"Worker did not finish successfully: {child.exitcode}")
    finally:
        for child in children:
            if child.is_alive():
                child.terminate()
                child.join(2)
        output.close()
    elapsed = time.monotonic() - started
    reset_s = steady_s = 0.0
    ordered = []
    for wave in range(len(SEEDS) // width):
        batch = [r["rows"][wave] for r in collected]
        steady_s += max(v["finished"] for v in batch) - min(v["started"] for v in batch)
        reset_s += max(v["reset_end"] for v in batch) - min(v["reset_start"] for v in batch)
        for r in batch:
            ordered.append(
                {k: v for k, v in r.items() if k not in ("started", "finished", "reset_start", "reset_end")}
            )
    steps = sum(v["env_steps"] for v in ordered)
    triplets = sum(v["triplets"] for v in ordered)
    return dict(
        workers=width,
        startup_s=max(r["ready"] for r in collected) - started,
        reset_and_initial_capture_s=reset_s,
        steady_s=steady_s,
        total_s=elapsed,
        env_steps=steps,
        current_camera_triplets=triplets,
        steady_steps_s=steps / steady_s,
        steady_triplets_s=triplets / steady_s,
        end_to_end_steps_s=steps / elapsed,
        child_cpu_s=sum(r["cpu_s"] for r in collected),
        peak_per_process_rss_bytes=max(r["rss_bytes"] for r in collected),
        seeds=sorted(ordered, key=lambda r: r["seed"]),
    ), collected[0]["engine"]


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--engine-dir", type=Path, required=True)
    cli.add_argument("--out", type=Path, required=True)
    args = cli.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    if sys.platform != "darwin":
        raise ValueError("This measurement expects macOS CGL and macOS RSS units")
    for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[key] = "1"
    os.environ.update(MUJOCO_GL="cgl", RC_RENDER_OFFSAMPLES="0")

    def sysctl(key):
        return subprocess.check_output(["sysctl", "-n", key], text=True).strip()

    ctx = mp.get_context("spawn")
    result = {
        "host": sysctl("machdep.cpu.brand_string"),
        "cpu_count": os.cpu_count(),
        "memory_bytes": int(sysctl("hw.memsize")),
        "initial_load_average": os.getloadavg(),
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "task": TASK,
        "seeds": SEEDS,
        "steps_per_seed": STEPS,
        "current_cameras": VIEWS,
        "jpeg_quality": 90,
        "step_to_capture_ratio": 1,
        "start_method": "spawn",
        "runs": [],
    }
    baseline = None
    for width in (1, 2, 4, 4, 2, 1):
        run, engine = timed_run(ctx, width, str(args.engine_dir))
        if baseline is None:
            baseline = run["seeds"]
        if run["seeds"] != baseline:
            raise ValueError(
                f"Cross-process seed outputs changed: expected {baseline}, observed {run['seeds']}"
            )
        if run["child_cpu_s"] > 60:
            raise RuntimeError("Child CPU exceeded 60 seconds: stopping additional configurations")
        result["engine"] = engine
        result["runs"].append(run)
        print(
            width,
            round(run["steady_steps_s"], 2),
            round(run["total_s"], 2),
            round(run["child_cpu_s"], 2),
            flush=True,
        )
    result["median_by_workers"] = {
        str(n): {
            key: statistics.median(r[key] for r in result["runs"] if r["workers"] == n)
            for key in (
                "startup_s",
                "reset_and_initial_capture_s",
                "steady_s",
                "total_s",
                "steady_steps_s",
                "steady_triplets_s",
                "end_to_end_steps_s",
                "child_cpu_s",
            )
        }
        for n in (1, 2, 4)
    }
    result["final_load_average"] = os.getloadavg()
    result["all_seed_observations_and_physics_identical"] = True
    args.out.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
