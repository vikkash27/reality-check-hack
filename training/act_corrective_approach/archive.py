"""Keep experiment outputs under content digests on the private Modal research volume."""

import argparse
import hashlib
import json
import subprocess
import tarfile
from pathlib import Path


def freeze(directory, tar_path, kind, output):
    with tarfile.open(tar_path, mode="x:") as tar:
        for path in sorted(directory.rglob("*")):
            if path.is_file():
                info = tarfile.TarInfo(str(path.relative_to(directory)))
                info.size = path.stat().st_size
                with path.open("rb") as f:
                    tar.addfile(info, f)
    with tar_path.open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    remote = f"runs/act-corrective-approach/artifacts/{kind}/{digest}.tar"
    volume = "reality-check-flux3-pilot"
    subprocess.run(
        ["modal", "volume", "put", "-e", "main", volume, str(tar_path), remote],
        check=True,
    )
    output.write_text(
        json.dumps(
            {
                "volume": volume,
                "path": remote,
                "sha256": digest,
                "bytes": tar_path.stat().st_size,
            },
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("directory", type=Path)
    p.add_argument("tar_path", type=Path)
    p.add_argument("kind", choices=("weights", "traces"))
    p.add_argument("output", type=Path)
    freeze(**vars(p.parse_args()))
