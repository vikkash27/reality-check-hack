"""One CPU pilot wave, with disjoint leases and a no-retry charge ceiling."""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import modal

from .cloud_image import BASE
from .cloud_worker import run
from .protocol import FAMILIES, case
from .publish import dump

REPO = Path(__file__).resolve().parents[2]


def launch(root, wave):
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
        memory=(3072, 3072),
        max_containers=8,
        scaledown_window=2,
        timeout=600,
        retries=0,
    )(run)
    jobs = [
        (
            f"{wave}-{j:03}",
            [case(FAMILIES[k % 3], 5002 + 2 * j + k // 3) for k in range(6)],
        )
        for j in range(32)
    ]
    smoke = (wave + "-smoke", [case(f, 5000) for f in FAMILIES])
    dump(dest / "leases.json", {"smoke": smoke, "jobs": jobs})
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

        first = call(smoke)
        if not first["receipt"]["shard"]:
            raise ValueError(
                "OSMesa smoke produced no physically verified demonstration"
            )
        with ThreadPoolExecutor(8) as pool:
            futures = [pool.submit(call, j) for j in jobs]
            for fut in as_completed(futures):
                fut.result()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("wave")
    a = p.parse_args()
    launch(a.root, a.wave)
