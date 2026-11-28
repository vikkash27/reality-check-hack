"""One CPU pilot wave, with disjoint leases and a no-retry charge ceiling."""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import modal

from .cloud_image import BASE
from .cloud_worker import run
from .publish import dump

REPO = Path(__file__).resolve().parents[2]


def launch(root, wave):
    from .protocol import require_active

    require_active(root)
    shared = root.parents[1]
    dest = root / "cloud" / wave
    dest.mkdir(exist_ok=False)
    image = BASE.add_local_file(
        root / "cloud/sources.tar.gz", remote_path="/sources.tar.gz"
    )
    image = image.add_local_dir(root / "extern", remote_path="/extern")
    image = image.add_local_dir(
        shared / "contestant-pack/engine",
        remote_path="/pack/engine",
        ignore=["**/__pycache__/**"],
    )
    image = image.add_local_file(
        shared / "contestant-pack/PUBLISHED_FROM", "/pack/PUBLISHED_FROM"
    )
    image = image.add_local_dir(
        shared / "flux-lead-data/pilot100/weights", remote_path="/weights", ignore=[]
    )
    for name in ("training", "data_pipeline", "rc_sdk"):
        image = image.add_local_dir(
            REPO / name, remote_path="/src/" + name, ignore=["**/__pycache__/**"]
        )
    app = modal.App("dex11-scale-" + wave)
    job = app.function(
        image=image,
        cpu=(3, 3),
        memory=(4096, 4096),
        single_use_containers=True,
        max_containers=8,
        scaledown_window=2,
        timeout=300,
        retries=0,
    )(run)
    previous = root / "cloud/pilot04"
    plan = json.loads((previous / "leases.json").read_text())
    completed = {}
    for receipt in previous.glob("*.ready.json"):
        for m in json.loads(receipt.read_text())["receipt"]["attempts"]:
            completed[m["seed"]] = m
    jobs = []
    for _, rows in [plan["smoke"], *plan["jobs"]]:
        for row in rows:
            ep = completed.get(row["seed"])
            if ep and (ep["admitted"] or not ep["steps"]):
                continue
            if ep:
                row = dict(row, recover_trajectory=ep["trajectory_sha256"])
            jobs.append((f"{wave}-{row['seed']}", [row]))
    if len(jobs) > 195:
        raise ValueError("Pilot lease ceiling exceeded")
    dump(dest / "leases.json", {"jobs": jobs})
    with modal.enable_output(), app.run(environment_name="main"):
        dump(dest / "app.json", {"app_id": app.app_id, "function": job.object_id})
        print("APP", app.app_id, "FUNCTION", job.object_id, flush=True)

        def call(pair):
            lease, rows = pair
            handle = job.spawn(lease, rows)
            dump(
                dest / (lease + ".call.json"),
                {"call": handle.object_id, "seeds": [r["seed"] for r in rows]},
            )
            result = handle.get()
            dump(dest / (lease + ".ready.json"), result)
            print(
                "READY",
                lease,
                handle.object_id,
                len(result["receipt"]["attempts"]),
                len((result["receipt"]["shard"] or {}).get("episodes", [])),
                flush=True,
            )
            return result

        with ThreadPoolExecutor(8) as pool:
            futures = [pool.submit(call, j) for j in jobs]
            for fut in as_completed(futures):
                try:
                    fut.result()
                except Exception as exc:  # noqa: BLE001 -- retain independent leases on remote failures
                    print("INPUT FAILED", repr(exc), flush=True)

    dump(dest / "closed.json", {"settled": True})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("wave")
    a = p.parse_args()
    launch(a.root, a.wave)
