"""Stage pinned sources and the 101 frozen parent identities for offline workers."""

import hashlib
import json
import os
import subprocess
import tarfile
from io import BytesIO
from pathlib import Path

HERE = Path(__file__).resolve().parent
SHARED = (
    Path(
        subprocess.check_output(
            ["git", "worktree", "list", "--porcelain"], text=True
        ).splitlines()[0][9:]
    )
    / ".local"
)
INDEX = "71cd7d2ebd87ca251868572531126a94360fcae76ddce4dae35bb20819a76077"
ACT = "2dd26b239ee9e7d9c9651623a97a83ad77bc3b05"
EXPERT = "7dc723c6ce81fac35d72a179f6be42bc5663d0c3"
GUARD = "e2fa168b232ea8c2d6fd2c94547f96cfd9a9cc3d"
STOCK = "03d8ec54292b89913c1c707f3738b4cf98b6d554"


def extract(dest, rev, *paths):
    blob = subprocess.check_output(["git", "archive", rev, *paths])
    with tarfile.open(fileobj=BytesIO(blob)) as t:
        t.extractall(dest, filter="data")


def stage(dest):
    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=False)
    extract(dest / "teacher", EXPERT)
    extract(
        dest,
        ACT,
        "training/act_bolt",
        "scripts/selftest.py",
        "scripts/make_example_weights.py",
        "scripts/sample_obs",
    )
    extract(
        dest,
        STOCK,
        "data_pipeline/public_curriculum",
        "data_pipeline/sim",
        *[
            p
            for p in subprocess.check_output(
                [
                    "git",
                    "ls-tree",
                    "-r",
                    "--name-only",
                    STOCK,
                    "training",
                    "data_pipeline",
                ],
                text=True,
            ).splitlines()
            if p.endswith(".py") and p.count("/") == 1
        ],
    )
    for name in ("participant", "run", "bridge"):
        extract(dest, GUARD, f"evaluation/challengers/act_bolt/{name}.py")
    from .physical import panel

    (dest / "evaluation/challengers/act_bolt/panel.json").write_text(
        json.dumps(panel())
    )
    index_bytes = Path(os.environ["CORRECTION_INDEX"]).read_bytes()
    if hashlib.sha256(index_bytes).hexdigest() != INDEX:
        raise ValueError("Wrong source index")
    source = json.loads(index_bytes)
    frozen = json.loads((dest / "training/act_bolt/parents.json").read_bytes())
    cases = {}
    for shard in source["shards"]:
        for entry in shard["episodes"]:
            if entry["parent"] not in frozen["train"]:
                continue
            seed = entry["seed"]
            ledger = json.loads(
                (SHARED / f"scale-public/v1/ledger/{seed}.json").read_bytes()
            )
            if (
                any(ledger[k] != v for k, v in entry.items())
                or seed not in source["selected_train_seeds"]
                or not ledger["admitted"]
                or not ledger["replayed"]
                or entry["split"] != "train"
            ):
                raise ValueError("Unverified episode lineage")
            cases[str(seed)] = {
                k: ledger[k]
                for k in (
                    "task",
                    "seed",
                    "ordinal",
                    "room",
                    "dx_m",
                    "parent",
                    "trajectory_sha256",
                    "initial_hash",
                )
            }
            cases[str(seed)]["initial_parts"] = ledger["scene"]["parts"]
    if (
        sorted(e["parent"] for e in cases.values()) != frozen["train"]
        or len(cases) != 101
    ):
        raise ValueError("Wrong corrective parent set")
    (dest / "cases.json").write_text(json.dumps(cases, sort_keys=True))
    pins = json.loads(
        subprocess.check_output(
            ["git", "show", STOCK + ":evaluation/evidence/run88-handoff/hf-pins.json"]
        )
    )
    weights = SHARED / "flux-lead-data/pilot100/weights"
    for name, sha in pins["source_files"].items():
        if hashlib.sha256((weights / name).read_bytes()).hexdigest() != sha:
            raise ValueError("Calibration mismatch")
    (dest / "manifest.json").write_text(
        json.dumps(
            {
                "schema_version": 3,
                "contract": "v0",
                "entry_point": "training.act_bolt.participant:Participant",
            }
        )
    )
    return dest


if __name__ == "__main__":
    import sys

    stage(sys.argv[1])
