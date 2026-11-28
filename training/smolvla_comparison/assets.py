"""Fetch and verify the pinned policy snapshot and processor assets before going offline."""

import argparse
import hashlib
import json
import shutil
import urllib.request
from pathlib import Path


def fetch(dest):
    for folder in ("base", "vlm"):
        manifest = Path(__file__).with_name("evidence") / (folder + "-source.json")
        spec = json.loads(manifest.read_bytes())
        out = dest / folder
        out.mkdir(parents=True, exist_ok=True)
        for name, expected in spec["files"].items():
            path = out / name
            if not path.exists():
                url = f"https://huggingface.co/{spec['repo']}/resolve/{spec['revision']}/{name}"
                tmp = path.with_suffix(path.suffix + ".partial")
                with (
                    urllib.request.urlopen(url, timeout=90) as stream,
                    tmp.open("wb") as f,
                ):
                    shutil.copyfileobj(stream, f)
                with tmp.open("rb") as f:
                    if hashlib.file_digest(f, "sha256").hexdigest() != expected:
                        raise ValueError(name)
                tmp.replace(path)
            with path.open("rb") as f:
                if hashlib.file_digest(f, "sha256").hexdigest() != expected:
                    raise ValueError(name)
        shutil.copyfile(manifest, out / "source.json")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dest", type=Path)
    fetch(parser.parse_args().dest)
