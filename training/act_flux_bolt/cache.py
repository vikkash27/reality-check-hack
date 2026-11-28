import io
import json
import tarfile
import time
from pathlib import Path

import numpy as np
import torch

from training.act_bolt.model import sha

from .encoder import SpatialEncoder
from .spec import BASE, DATA, ROLES, RUN


def prepare():
    source = Path("/volume/datasets/act-bolt-v1") / DATA
    if sha(source / "manifest.json") != DATA:
        raise ValueError("Release hash mismatch")
    manifest = json.loads((source / "manifest.json").read_bytes())
    frozen = json.loads(Path("/team/training/act_bolt/parents.json").read_bytes())
    encoder = SpatialEncoder(Path("/volume/models") / BASE)
    cache = RUN / "cache"
    cache.mkdir(parents=True, exist_ok=False)
    rows = {}
    sums = {}
    start = time.monotonic()
    for split, expected in frozen.items():
        episodes = [ep for ep in manifest["parents"] if ep["split"] == split]
        if sorted(ep["parent"] for ep in episodes) != expected:
            raise ValueError("Parent split mismatch")
        dest = cache / split
        dest.mkdir(exist_ok=True)
        rows[split] = 0
        for ep in episodes:
            p = source / ep["raw"]
            if sha(p) != ep["raw_sha256"]:
                raise ValueError("Parent archive mismatch")
            with tarfile.open(p) as tar:

                def read(name):
                    return tar.extractfile(name).read()

                with np.load(
                    io.BytesIO(read("trajectory.npz")), allow_pickle=False
                ) as z:
                    frames = z["call_step"][z["call_step"] + 8 <= len(z["state"])]
                    state = z["state"][frames]
                    actions = z["action"][frames[:, None] + np.arange(8)[None]]
                if len(frames) != ep["windows8"]:
                    raise ValueError("Window count mismatch")
                maps = []
                for t in frames:
                    # Match the live kernel batch shape exactly, including on the parity check.
                    jpeg = [read(f"{t}-{role}.jpg") for role in ROLES]
                    maps.append(encoder.batch(jpeg).cpu().numpy())
                    if not sums and len(maps) == 1:
                        for role, payload in zip(ROLES, jpeg):
                            (cache / (role + ".jpg")).write_bytes(payload)
                        np.save(cache / "parity.npy", maps[0])
                path = dest / f"{ep['seed']}.npz"
                np.savez(
                    path,
                    images=np.stack(maps),
                    action=actions,
                    state=state,
                    seeds=np.full(len(frames), ep["seed"]),
                    frames=frames,
                )
                sums[str(path.relative_to(cache))] = sha(path)
            rows[split] += len(frames)
            print(
                split,
                ep["seed"],
                rows[split],
                round(time.monotonic() - start, 1),
                flush=True,
            )
    if rows != {"train": 3942, "validation": 161}:
        raise ValueError("Window totals differ")
    record = {
        "source": DATA,
        "base": BASE,
        "files": sums,
        "rows": rows,
        "seconds": time.monotonic() - start,
        "gpu": torch.cuda.get_device_name(),
        "peak_bytes": torch.cuda.max_memory_allocated(),
    }
    (cache / "complete.json").write_text(json.dumps(record, indent=2))


if __name__ == "__main__":
    prepare()
