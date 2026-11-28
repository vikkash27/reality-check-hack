"""Assemble a cumulative FLUX manifest from downloaded, verified shard archives."""

import argparse
import json
import os
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

from training.playground_fit_data import sha256
from training.transfer_fit_data import read

from .protocol import HERE, TEACHER, cases
from .routing import routing


def assemble(root, catalog, count):
    catalog_bytes = catalog.read_bytes()
    entries = json.loads(catalog_bytes)
    if not 1 <= count <= min(12, len(entries)):
        raise ValueError("Choose a nonempty contiguous prefix of available shards")
    output = root / f"release-v2-{count:02}"
    receipts = []
    rows = []
    episodes = {}
    files = set()
    with TemporaryDirectory(dir=root) as tmp:
        stage = Path(tmp) / "release"
        stage.mkdir()
        for i, entry in enumerate(entries[:count]):
            name = f"shard-{i:02}"
            folder = root / name
            if (
                entry["shard"] != name
                or sha256(folder / "manifest.json") != entry["manifest_sha256"]
            ):
                raise ValueError(f"Unverified shard {i}")
            doc = json.loads((folder / "manifest.json").read_text())
            source = doc["source"]
            if source["teacher"] != TEACHER or source["protocol_sha256"] != sha256(
                HERE / "protocol.py"
            ):
                raise ValueError("Wrong teacher or split protocol")
            expected = {
                f"{c['parent']}/{c['variant']}": c
                for arm in ("train", "validation")
                for c in cases(arm)
                if c["shard"] == i
            }
            if (
                set(source["episodes"]) != set(expected)
                or set(expected) & episodes.keys()
            ):
                raise ValueError("Incomplete or duplicated episode ledger")
            episodes.update(source["episodes"])
            if sha256(folder / "offline.json") != source["offline_sha256"]:
                raise ValueError("Invalid layout/outcome ledger")
            for row in doc["windows"]:
                case = expected[f"{row['parent']}/{row['variant']}"]
                ep = episodes[f"{row['parent']}/{row['variant']}"]
                fn = row["file"]
                if (
                    any(row[k] != v for k, v in case.items())
                    or not ep["replayed"]
                    or not ep["success"]
                    or Path(fn).name != fn
                    or fn in files
                    or sha256(folder / fn) != row["sha256"]
                ):
                    raise ValueError(f"Invalid window {fn}")
                files.add(fn)
                try:
                    os.link(folder / fn, stage / fn)
                except OSError:
                    shutil.copyfile(folder / fn, stage / fn)
                route = routing(row["instruction"])
                if route == "unknown":
                    raise ValueError(
                        f"Unrecognised stock instruction: {row['instruction']}"
                    )
                rows.append({**row, "route": route})
            receipts.append(
                dict(
                    name=name,
                    manifest_sha256=entry["manifest_sha256"],
                    tar_sha256=entry["tar_sha256"],
                )
            )
        manifest = dict(
            source=dict(shards=receipts, teacher=TEACHER, episodes=episodes),
            windows=rows,
        )
        (stage / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        if (
            output.exists()
            and (output / "manifest.json").read_bytes()
            != (stage / "manifest.json").read_bytes()
        ):
            raise ValueError("Conflicting existing release")
        dataset = output if output.exists() else stage
        # Read the actual published bytes on a repeat run, without a second in-memory copy.
        loaded, arrays, _ = read([dataset])
        if len(loaded) != len(rows) or len(arrays) != len(rows):
            raise ValueError("FLUX reader lost rows")
        ready = {
            "windows": len(rows),
            "manifest_sha256": sha256(dataset / "manifest.json"),
        }
        if dataset == output:
            if json.loads((output / "READY.json").read_text()) != ready:
                raise ValueError("Existing readiness receipt changed")
        else:
            (stage / "READY.json").write_text(json.dumps(ready, indent=2) + "\n")
            stage.rename(output)
    return output


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("catalog", type=Path)
    p.add_argument("--shards", type=int)
    args = p.parse_args()
    n = args.shards or len(json.loads(args.catalog.read_text()))
    output = assemble(args.root, args.catalog, n)
    print(output, (output / "READY.json").read_text())
