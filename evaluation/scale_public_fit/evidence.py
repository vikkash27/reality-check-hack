"""Publish immutable private weights and independent trial receipts after each benchmark."""

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import tarfile
import tempfile

VOLUME = "reality-check-flux3-pilot"


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def preserve(work, dest, n):
    import modal

    directory = dest / str(n)
    directory.mkdir(exist_ok=True, parents=True)
    fit = work / f"fit-{n}"
    metrics = json.loads((fit / "fit.json").read_bytes())
    index = work / f"index-{n}.json"
    proof = dict(
        index_sha256=sha(index),
        index_path=f"datasets/scale-public/v1/indexes/{sha(index)}.json",
        evaluated_source=subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True
        ).strip(),
        phases={},
        rtx_seconds_for_local_candidate=0,
    )
    for label in ("development", "sealed") if n == 1000 else ("development",):
        bench = work / f"{label}-{n}"
        for name in ("freeze", "summary"):
            shutil.copy2(bench / f"{name}.json", directory / f"{label}-{name}.json")
        rows = [json.loads(p.read_bytes()) for p in sorted(bench.glob("[0-9]*.json"))]
        filename = directory / f"{label}-episodes.jsonl"
        filename.write_text("".join(json.dumps(r, sort_keys=True) + "\n" for r in rows))
        proof["phases"][label] = dict(episodes=len(rows), sha256=sha(filename))
    shutil.copy2(work / f"selftest-{n}.log", directory / "selftest.txt")
    shutil.copy2(fit / "fit.json", directory / "fit.json")
    volume = modal.Volume.from_name(VOLUME, environment_name="main")
    with tempfile.TemporaryDirectory() as tmp:
        file = Path(tmp) / "models.tar"
        with tarfile.open(file, "w") as tar:
            for f in sorted(fit.iterdir()):
                tar.add(f, arcname=f.name)
        token = sha(file)
        remote = f"runs/scale-public-fit/models/{token}.tar"
        try:
            with volume.batch_upload() as batch:
                batch.put_file(file, remote)
        except FileExistsError:
            pass
        h = hashlib.sha256()
        for chunk in volume.read_file(remote):
            h.update(chunk)
        if h.hexdigest() != token:
            raise ValueError("private model readback mismatch")
        proof["models"] = dict(
            volume=VOLUME,
            path=remote,
            sha256=token,
            bytes=file.stat().st_size,
            weights={k: v["weights_sha256"] for k, v in metrics["modes"].items()},
        )
    (directory / "receipt.json").write_text(json.dumps(proof, indent=2) + "\n")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("work", type=Path)
    cli.add_argument("dest", type=Path)
    cli.add_argument("milestone", type=int, choices=(100, 300, 1000))
    a = cli.parse_args()
    preserve(a.work, a.dest, a.milestone)
