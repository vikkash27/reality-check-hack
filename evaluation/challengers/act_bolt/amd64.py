"""Run the exact staged snapshot on one network-isolated RTX PRO 6000."""

import argparse
import hashlib
import json
import os
import platform
import statistics
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

IMAGE = "ghcr.io/lucasucal/rc-policy@sha256:35798e9e7beb1bad67e375b3b8b6ad4173672dd4bd72c33e182bfba9ea3850f4"


def probe():
    from importlib.metadata import version

    assert platform.machine() == "x86_64"
    identity = json.loads(Path("/gate/identity.json").read_bytes())
    for name, expected in identity["files"].items():
        base, relative = name.split("/", 1)
        path = Path("/submission" if base == "source" else "/weights") / relative
        if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError(f"Wrong mounted file {path}")
    scratch = Path("/scratch")
    scratch.mkdir(exist_ok=True)
    os.chown(scratch, 10001, 10001)
    os.setgroups([])
    os.setgid(10001)
    os.setuid(10001)
    os.chdir("/submission")
    py = sys.executable
    subprocess.run(
        [py, "-I", "-m", "rc_runtime", "--selfcheck", "--submission", "/submission"],
        check=True,
    )
    check = subprocess.check_output(
        [py, "-I", "scripts/selftest.py", "--weights", "/weights"], text=True
    )
    print(check, flush=True)
    if not check.rstrip().endswith("ALL PASS"):
        raise ValueError("Actual model self-test did not pass")
    gpu = subprocess.check_output(
        [
            "nvidia-smi",
            "--query-gpu=name,driver_version,memory.total",
            "--format=csv,noheader",
        ],
        text=True,
    ).strip()
    t = time.monotonic()
    proc = subprocess.Popen([py, "-I", "-m", "rc_runtime"], cwd="/submission")
    try:
        for _ in range(450):
            if proc.poll() is not None:
                raise RuntimeError("Judging runtime exited")
            try:
                with urllib.request.urlopen(
                    "http://127.0.0.1:8080/readyz", timeout=2
                ) as stream:
                    ready = json.load(stream)
            except OSError:
                ready = {}
            if ready.get("ready"):
                break
            time.sleep(0.2)
        else:
            raise TimeoutError("Judging runtime did not become ready")
        startup = time.monotonic() - t
        packets = [
            json.loads(p.read_bytes())
            for p in sorted(Path("/gate/packets").glob("*.json"))
        ]
        assert len(packets) == 3
        times = []
        for i in range(33):
            packet = dict(
                packets[i % 3],
                episode_id=f"public-calibration-{i}",
                task_id="bolt_to_tray",
            )
            t = time.monotonic()
            request = urllib.request.Request(
                "http://127.0.0.1:8080/act",
                data=json.dumps(packet).encode(),
                headers={"Content-Type": "application/json"},
            )
            with urllib.request.urlopen(request, timeout=20) as stream:
                answer = json.load(stream)
                assert stream.headers["X-RC-Episode-Id"] == packet["episode_id"]
                assert stream.headers["X-RC-Step"] == "0"
            ms = (time.monotonic() - t) * 1000
            assert answer["episode_id"] == packet["episode_id"] and answer["step"] == 0
            assert len(answer["action"]["actions"]) == 4
            if i >= 3:
                times.append(ms)
        print(
            "BENCHMARK",
            json.dumps(
                {
                    "platform": platform.platform(),
                    "gpu": gpu,
                    "uid": os.getuid(),
                    "lerobot": version("lerobot"),
                    "torch": version("torch"),
                    "ready": ready,
                    "startup_s": startup,
                    "public_reset_http_calls": len(times),
                    "p50_ms": statistics.median(times),
                    "p95_nearest_rank_ms": sorted(times)[28],
                    "max_ms": max(times),
                    "samples_ms": times,
                    "gpu_memory_after_warmup": subprocess.check_output(
                        [
                            "nvidia-smi",
                            "--query-gpu=memory.used",
                            "--format=csv,noheader",
                        ],
                        text=True,
                    ).strip(),
                }
            ),
            flush=True,
        )
    finally:
        proc.terminate()
        proc.wait(timeout=20)


def launch(bundle, pack, packets, out):
    import modal

    out.mkdir(parents=True, exist_ok=False)
    # Copy only the manifest-listed files. Keep the authenticated HF/model volume out of the sandbox.
    import shutil

    with tempfile.TemporaryDirectory() as tmp:
        stage = Path(tmp)
        identity = json.loads((bundle / "identity.json").read_bytes())
        for rel in identity["files"]:
            dest = stage / rel
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(bundle / rel, dest)
        for d in ("scripts", "examples"):
            shutil.copytree(pack / "starter" / d, stage / "source" / d)
        with modal.App("dex16-act-bolt-judge-probe").run(
            environment_name="main"
        ) as app:
            img = modal.Image.from_registry(
                IMAGE, setup_dockerfile_commands=["USER root", "ENTRYPOINT []"]
            )
            img = (
                img.add_local_dir(stage / "source", "/submission")
                .add_local_dir(stage / "weights", "/weights")
                .add_local_file(bundle / "identity.json", "/gate/identity.json")
                .add_local_dir(packets, "/gate/packets")
                .add_local_file(__file__, "/gate/probe.py")
            )
            img.build(app)
            t = time.time()
            sb = modal.Sandbox.create(
                "/opt/venv/bin/python",
                "-u",
                "/gate/probe.py",
                "probe",
                app=app,
                image=img,
                gpu="RTX-PRO-6000",
                cpu=4,
                memory=12288,
                timeout=360,
                block_network=True,
                env={
                    "RC_WEIGHTS_DIR": "/weights",
                    "HF_HUB_OFFLINE": "1",
                    "PYTHONDONTWRITEBYTECODE": "1",
                    "HOME": "/scratch",
                    "TMPDIR": "/scratch",
                    "OMP_NUM_THREADS": "1",
                },
            )
            receipt = {
                "app_id": app.app_id,
                "sandbox_id": sb.object_id,
                "image": IMAGE,
                "modal_image": img.object_id,
                "gpu": "RTX-PRO-6000",
                "cpus": 4,
                "memory_mib": 12288,
                "cap_s": 360,
                "checkpoint_sha256": identity["checkpoint_sha256"],
            }
            try:
                with (out / "stdout.log").open("w") as log:
                    for line in sb.stdout:
                        log.write(line)
                        log.flush()
                sb.wait(raise_on_termination=False)
                receipt["exit"] = sb.returncode
                (out / "stderr.log").write_text(sb.stderr.read())
            finally:
                sb.terminate()
                receipt["sandbox_elapsed_s"] = time.time() - t
                (out / "receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
            if receipt["exit"] != 0:
                raise RuntimeError(f"GPU probe failed; see {out}")


if __name__ == "__main__":
    if sys.argv[1:] == ["probe"]:
        probe()
    else:
        parser = argparse.ArgumentParser()
        for key in ("bundle", "pack", "packets", "out"):
            parser.add_argument(key, type=Path)
        launch(**vars(parser.parse_args()))
