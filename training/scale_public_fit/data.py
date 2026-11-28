"""Cache compact policy inputs only from verified, immutable shard manifests."""

import argparse
import hashlib
import json
import os
from collections import defaultdict
from pathlib import Path
import sys
import tempfile
import time

import numpy as np
from PIL import Image

from training.flux_goals import STREAMS
from training.transfer_fit_data import read

FAMILIES = ("bolt", "washer", "fixture")
PER_PARENT = 36


def tiny(arrays):
    return np.stack(
        [
            np.asarray(
                Image.fromarray(arrays[k][0].transpose(1, 2, 0)).resize(
                    (40, 24), Image.Resampling.BILINEAR
                )
            )
            for k in STREAMS
        ]
    )


def pack(windows):
    images, state, action, frame = [], [], [], []
    for row, a in windows:
        images.append(tiny(a))
        state.append(a["state"])
        action.append(a["action"][:6])
        frame.append(row["frame"])
    return dict(
        images=np.stack(images),
        state=np.stack(state),
        action=np.stack(action),
        frame=np.array(frame, dtype=np.int32),
    )


def stock(source, out):
    doc = json.loads((source / "manifest.json").read_bytes())
    assert (
        hashlib.sha256((source / "manifest.json").read_bytes()).hexdigest()
        == json.loads((source / "READY.json").read_bytes())["manifest_sha256"]
    )
    groups = defaultdict(list)
    for row in doc["windows"]:
        ep = doc["source"]["episodes"][row["parent"] + "/" + row["variant"]]
        if (
            row["variant"] == "clean"
            and ep["success"]
            and ep["replayed"]
            and not ep["protective_stop"]
        ):
            groups[row["parent"]].append(row)
    # The stock reader validates an independent validation split in the same read.
    # Only train arrays are written to the smoke cache.
    with tempfile.TemporaryDirectory() as temp:
        root = Path(temp)
        subset = [
            rows[i]
            for rows in groups.values()
            for i in np.linspace(0, len(rows) - 1, min(5, len(rows)))
            .round()
            .astype(int)
        ]
        for row in subset:
            os.link(source / row["file"], root / row["file"])
        (root / "manifest.json").write_text(json.dumps(dict(doc, windows=subset)))
        rows, arrays, _ = read([root])
        by_seed = defaultdict(list)
        for row in rows:
            if row["split"] == "train":
                by_seed[row["seed"]].append((row, arrays[row["file"]]))
        out.mkdir(parents=True, exist_ok=True)
        for seed, group in by_seed.items():
            row = group[0][0]
            family = (
                "fixture"
                if row["task"] != "bolt_to_tray"
                else ("washer" if seed % 2 else "bolt")
            )
            np.savez_compressed(out / f"{seed}.npz", **pack(group), family=family)
        print("Stock smoke training parents", len(by_seed), flush=True)


def cache(index, out, loader):
    sys.path.insert(0, str(loader))
    from scale_public import load

    doc = load.index(str(index))
    out.mkdir(parents=True, exist_ok=True)
    counts = {family: 0 for family in FAMILIES}
    for shard in doc["shards"]:
        if min(counts.values()) >= 100:
            break
        for ep in shard["episodes"]:
            if ep["split"] == "train":
                counts[ep["family"]] += 1
        receipt = out / (shard["sha256"] + ".json")
        if receipt.is_file():
            continue
        eps = [e for e in shard["episodes"] if e["split"] == "train"]
        if any(
            e["family"] not in FAMILIES
            or e["parent"].split(":")[-1] != str(e["seed"])
            or 7942500 <= e["seed"] < 7942532
            for e in eps
        ):
            raise ValueError("unexpected training identity")
        with tempfile.TemporaryDirectory() as temp:
            one = dict(doc, shards=[shard])
            single = Path(temp) / "index.json"
            single.write_text(json.dumps(one))
            import itertools

            seen = []
            for seed, group in itertools.groupby(
                load.windows(str(single), split="train", per_episode=PER_PARENT),
                lambda item: item[0]["seed"],
            ):
                ep = next(e for e in eps if e["seed"] == seed)

                def checked():
                    for row, arrays in group:
                        if (
                            row["split"] != "train"
                            or row["variant"] != "clean"
                            or row["parent"] != ep["parent"]
                        ):
                            raise ValueError("unexpected train row")
                        yield row, arrays

                with (out / "partial.npz").open("wb") as f:
                    np.savez_compressed(
                        f, **pack(checked()), family=ep["family"], shard=shard["sha256"]
                    )
                os.replace(out / "partial.npz", out / f"{seed}.npz")
                seen.append(seed)
            if sorted(seen) != sorted(e["seed"] for e in eps):
                raise ValueError("missing verified training parent")
        tmp = receipt.with_suffix(".partial")
        tmp.write_text(json.dumps(eps))
        tmp.replace(receipt)
        print("Verified cache", shard["sha256"], len(eps), flush=True)
    return min(counts.values()) >= 100


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--loader", type=Path)
    p.add_argument("--watch", action="store_true")
    a = p.parse_args()
    if not a.loader:
        stock(a.source, a.out)
    else:
        while True:
            complete = cache(a.source, a.out, a.loader)
            if complete or not a.watch:
                break
            time.sleep(10)
