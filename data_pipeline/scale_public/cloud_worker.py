"""A bounded Modal CPU lease. Its result is eligible only after private volume readback."""

import hashlib
import json
import os
import subprocess
import tarfile
import tempfile
import time
from pathlib import Path


def run(lease, rows):
    import modal

    from data_pipeline.scale_public.episode import one
    from data_pipeline.scale_public.publish import PREFIX, VOLUME, digest, upload
    from data_pipeline.sim import engine

    if not Path("/bundle/teacher/manifest.json").is_file():
        Path("/bundle").mkdir(exist_ok=True)
        subprocess.run(
            [
                "tar",
                "--no-same-owner",
                "--warning=no-unknown-keyword",
                "-xzf",
                "/sources.tar.gz",
                "-C",
                "/bundle",
            ],
            check=True,
        )
    os.chdir("/bundle/proof")
    subprocess.run(
        ["git", "config", "--global", "--add", "safe.directory", "/bundle/proof"],
        check=True,
    )
    subprocess.run(
        ["git", "config", "--global", "--add", "safe.directory", "/bundle/teacher"],
        check=True,
    )
    started = time.monotonic()
    cpu = time.process_time()
    volume = modal.Volume.from_name(VOLUME, environment_name="main")
    meta = []
    episodes = []
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        for name in ("ledger", "pending", "staging"):
            (root / name).mkdir()
        for row in rows:
            row = dict(row)
            expected = row.pop("recover_trajectory", None)
            m = one(row, root)
            if expected and m.get("trajectory_sha256") != expected:
                raise ValueError(f"Cloud reproduction mismatch for {m['seed']}")
            m["collector_platform"] = "linux-amd64-osmesa"
            if not expected:
                meta.append(m)
            if m["admitted"] and not expected:
                episodes.append(
                    {
                        k: m[k]
                        for k in (
                            "seed",
                            "split",
                            "family",
                            "room",
                            "parent",
                            "initial_hash",
                            "steps",
                            "trajectory_sha256",
                        )
                    }
                )
        shard = None
        if episodes:
            archive = root / "data.tar.zst"
            with (
                archive.open("wb") as f,
                subprocess.Popen(
                    ["zstd", "-q", "-3", "--long=25", "-c"],
                    stdin=subprocess.PIPE,
                    stdout=f,
                ) as z,
            ):
                with tarfile.open(fileobj=z.stdin, mode="w|") as tar:
                    for ep in episodes:
                        p = root / "pending" / (str(ep["seed"]) + ".tar")
                        tar.add(p, arcname=p.name)
                z.stdin.close()
                if z.wait():
                    raise RuntimeError("compressor failed")
            sha = digest(archive)
            remote = f"{PREFIX}/shards/{sha}.tar.zst"
            upload(volume, archive, remote)
            shard = {
                "path": remote,
                "sha256": sha,
                "bytes": archive.stat().st_size,
                "episodes": episodes,
            }
        event_shard = None
        files = sorted((root / "events").glob("*.tar"))
        if files:
            event_tar = root / "critique.tar"
            with tarfile.open(event_tar, "w") as tar:
                for file in files:
                    tar.add(file, arcname=file.name)
            event_sha = digest(event_tar)
            event_remote = f"{PREFIX}/critique/shards/{event_sha}.tar"
            upload(volume, event_tar, event_remote)
            event_shard = {
                "path": event_remote,
                "sha256": event_sha,
                "bytes": event_tar.stat().st_size,
                "keys": [p.stem for p in files],
            }
        result = {
            "critique": event_shard,
            "lease": lease,
            "shard": shard,
            "attempts": meta,
            "seconds": time.monotonic() - started,
            "cpu_seconds": time.process_time() - cpu,
            "task_id": modal.current_input_id(),
            "function_call_id": modal.current_function_call_id(),
            "runtime": engine.provenance(engine.load()),
        }
        receipt = root / "receipt.json"
        receipt.write_text(
            json.dumps(result, sort_keys=True, default=lambda a: a.tolist()) + "\n"
        )
        receipt_sha = hashlib.sha256(receipt.read_bytes()).hexdigest()
        receipt_path = f"{PREFIX}/cloud/{lease}/{receipt_sha}.json"
        upload(volume, receipt, receipt_path)
        return {
            "receipt": json.loads(receipt.read_text()),
            "path": receipt_path,
            "sha256": receipt_sha,
        }
