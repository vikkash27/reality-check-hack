"""Download and verify content-addressed public curriculum shards from the team volume."""

import argparse
import hashlib
import json
import subprocess
import tarfile
from pathlib import Path
from tempfile import TemporaryDirectory

from .assemble import assemble

VOLUME = "reality-check-flux3-pilot"


def fetch(root, catalog, count):
    items = json.loads(catalog.read_text())[:count]
    root.mkdir(exist_ok=True, parents=True)
    for i, item in enumerate(items):
        shard = f"shard-{i:02}"
        if item["shard"] != shard:
            raise ValueError("Out-of-order shard catalog")
        if (root / shard).is_dir():
            continue  # assemble verifies the manifest and every window before admission.
        with TemporaryDirectory(dir=root) as work:
            work = Path(work)
            archive = work / "data.tar"
            subprocess.run(
                ["modal", "volume", "get", VOLUME, item["volume_path"], str(archive)],
                check=True,
            )
            with archive.open("rb") as stream:
                if (
                    hashlib.file_digest(stream, "sha256").hexdigest()
                    != item["tar_sha256"]
                ):
                    raise ValueError(f"Archive checksum mismatch: {shard}")
            with tarfile.open(archive) as stream:
                for member in stream:
                    parts = Path(member.name).parts
                    if (parts != (shard,) or not member.isdir()) and (
                        len(parts) != 2
                        or parts[0] != shard
                        or parts[1] in (".", "..")
                        or not member.isfile()
                    ):
                        raise ValueError(f"Unexpected archive member: {member.name}")
                    stream.extract(member, work, filter="data")
            (work / shard).rename(root / shard)
    return assemble(root, catalog, count)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument(
        "--catalog", type=Path, default=Path(__file__).with_name("shards.json")
    )
    p.add_argument("--shards", type=int)
    a = p.parse_args()
    print(fetch(a.root, a.catalog, a.shards or len(json.loads(a.catalog.read_text()))))
