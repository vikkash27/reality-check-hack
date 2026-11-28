"""Verify local compressed rollout traces and publish plain JSON repository evidence."""

import argparse
import gzip
import hashlib
import json
from pathlib import Path


def verified_trace(report_path):
    report = json.loads(report_path.read_bytes())
    plain = report_path.with_suffix(".trace.json")
    path = plain if plain.exists() else report_path.with_suffix(".json.gz")
    payload = path.read_bytes()
    if hashlib.sha256(payload).hexdigest() != report["trace_sha256"]:
        raise ValueError(f"Trace digest mismatch in {path}")
    return payload if path == plain else gzip.decompress(payload)


def publish(source, destination):
    destination.mkdir(parents=True, exist_ok=True)
    for filename in sorted(source.glob("*.json.gz")):
        path = filename.with_suffix("")
        original = json.loads(path.read_bytes())
        raw = verified_trace(path)
        updated = dict(
            original,
            compressed_trace_sha256=original["trace_sha256"],
            trace_sha256=hashlib.sha256(raw).hexdigest(),
        )
        (destination / path.with_suffix(".trace.json").name).write_bytes(raw)
        (destination / path.name).write_text(json.dumps(updated, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    publish(**vars(parser.parse_args()))
