"""Publish and stream short decision transitions under their original train/development parent."""

import argparse
import io
import json
import os
import tarfile
import time
from pathlib import Path


def publish(root):
    import modal

    from .protocol import require_active
    from .publish import PREFIX, VOLUME, digest, dump, upload

    require_active(root)
    volume = modal.Volume.from_name(VOLUME, environment_name="main")
    index = root / "critique-index.json"
    shards = json.loads(index.read_text())["shards"] if index.exists() else []
    known = {p for shard in shards for p in shard["keys"]}
    processed = set()

    def update():
        tmp = root / "staging/critique-index.json"
        dump(tmp, {"role": "critique", "shards": shards})
        ident = digest(tmp)
        upload(volume, tmp, f"{PREFIX}/critique/indexes/{ident}.json")
        os.replace(tmp, index)
        print("CRITIQUE", len(known), ident, flush=True)

    while True:
        added = False
        for receipt in sorted((root / "cloud").glob("*/*.ready.json")):
            if receipt.name in processed:
                continue
            remote = json.loads(receipt.read_text())["receipt"].get("critique")
            if remote and not known.issuperset(remote["keys"]):
                if known.intersection(remote["keys"]):
                    raise ValueError("Partially overlapping cloud critique shard")
                shards.append(remote)
                known.update(remote["keys"])
                added = True
            processed.add(receipt.name)
        if added:
            update()
        paths = sorted((root / "events").glob("*.tar"))
        for p in paths:
            if p.stem in known:
                p.unlink(missing_ok=True)
        paths = [p for p in paths if p.stem not in known]
        if not paths:
            if (root / "events-complete").exists():
                return
            time.sleep(2)
            continue
        if len(paths) < 12 and not (root / "events-complete").exists():
            time.sleep(2)
            continue
        selected = paths[:24]
        archive = root / "staging/critique-upload.tar"
        with tarfile.open(archive, "w") as tar:
            for p in selected:
                tar.add(p, arcname=p.name)
        sha = digest(archive)
        remote = f"{PREFIX}/critique/shards/{sha}.tar"
        upload(volume, archive, remote)
        keys = [p.stem for p in selected]
        shards.append(
            {
                "path": remote,
                "sha256": sha,
                "bytes": archive.stat().st_size,
                "keys": keys,
            }
        )
        known.update(keys)
        update()
        archive.unlink()


def pairs(source, split="train"):
    import numpy as np
    from PIL import Image

    from training.playground_fit_data import frame_array

    from .load import get

    path = Path(source)
    if path.is_file():
        doc = json.loads(path.read_text())
    else:
        with get(
            f"datasets/scale-public/v1/critique/indexes/{source}.json", source
        ) as tmp:
            doc = json.loads(tmp.read_text())
    for shard in doc["shards"]:
        with get(shard["path"], shard["sha256"]) as tmp, tarfile.open(tmp) as outer:
            for member in outer:
                if (
                    "fit_allowed_seeds" in doc
                    and Path(member.name).stem not in doc["fit_allowed_seeds"]
                ):
                    continue
                with tarfile.open(fileobj=outer.extractfile(member)) as inner:
                    meta = json.load(inner.extractfile("events.json"))
                    if meta["split"] != split:
                        continue
                    with np.load(
                        io.BytesIO(inner.extractfile("commands.npz").read()),
                        allow_pickle=False,
                    ) as npz:
                        labels = dict(npz)
                    issued = labels["requested"]
                    if "intervention" in meta:
                        with np.load(
                            io.BytesIO(inner.extractfile("intervention.npz").read()),
                            allow_pickle=False,
                        ) as perturbation:
                            issued = perturbation["planned"]
                    indices = {int(t): i for i, t in enumerate(labels["frames"])}

                    def rgb(prefix, roles=meta["view_order"]):
                        result = {}
                        for role in roles:
                            with Image.open(
                                inner.extractfile(f"{prefix}-{role}.jpg")
                            ) as im:
                                result[role] = frame_array(im)
                        return result

                    goal = rgb("goal")
                    for event in meta["records"]:
                        pre, post = event["pre"], event["post"]
                        public = {
                            "instruction": meta["instruction"],
                            "goal": goal,
                            "before": rgb(pre),
                            "after": rgb(post),
                            "before_state": labels["state"][indices[pre]],
                            "after_state": labels["state"][indices[post]],
                            "command_history": issued[pre:post],
                            "step": post,
                        }
                        supervision = dict(
                            **event, outcome=meta["outcome"], parent=meta["parent"]
                        )
                        supervision["applied_history"] = labels["action"][pre:post]
                        if "intervention" in meta:
                            supervision["intervention"] = meta["intervention"]
                        yield public, supervision


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    publish(cli.parse_args().root)
