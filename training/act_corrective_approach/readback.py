"""Download a completed experiment checkpoint and verify every file before evaluation."""

import argparse
import hashlib
import json
import subprocess
from pathlib import Path

VOLUME = "reality-check-flux3-pilot"


def readback(run, arm, local, evidence):
    path = f"runs/act-corrective-approach/{run}/{arm}"
    local.mkdir(parents=True, exist_ok=False)
    subprocess.run(
        [
            "modal",
            "volume",
            "get",
            "-e",
            "main",
            VOLUME,
            path + "/step-00500",
            str(local),
        ],
        check=True,
    )
    checkpoint = local / "step-00500"
    hashes = json.loads((checkpoint / "identity.json").read_bytes())
    for name, expected in hashes.items():
        file = checkpoint / name
        if (
            not file.resolve().is_relative_to(checkpoint.resolve())
            or hashlib.sha256(file.read_bytes()).hexdigest() != expected
        ):
            raise ValueError("Checkpoint readback digest mismatch")
    for name in ("selftest.txt", "guard-selftest.txt"):
        if "ALL PASS" not in (checkpoint / name).read_text().splitlines():
            raise ValueError("Snapshot self-test missing")
    subprocess.run(
        [
            "modal",
            "volume",
            "get",
            "-e",
            "main",
            VOLUME,
            path + "/result.json",
            str(local / "result.json"),
        ],
        check=True,
    )
    result = json.loads((local / "result.json").read_bytes())
    if hashes["model.safetensors"] != result["model_sha256"]:
        raise ValueError("Fit and snapshot identities differ")
    evidence.mkdir(parents=True, exist_ok=False)
    for name in ("selftest.txt", "guard-selftest.txt", "identity.json"):
        (evidence / name).write_bytes((checkpoint / name).read_bytes())
    (evidence / "result.json").write_text(
        json.dumps({**result, "volume": VOLUME, "path": path + "/step-00500"}, indent=2)
        + "\n"
    )
    return checkpoint


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("run")
    p.add_argument("arm", choices=("control", "corrected"))
    p.add_argument("local", type=Path)
    p.add_argument("evidence", type=Path)
    print(readback(**vars(p.parse_args())))
