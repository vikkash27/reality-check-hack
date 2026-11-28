"""Derive missing review pairs from retained successes or reproduce our own failure journal."""

import argparse
import io
import json
import subprocess
import tarfile
from pathlib import Path
from tempfile import TemporaryDirectory

from .decisions import decisions
from .episode import RETRY, retry_teacher, runtime
from .load import get, index
from .protocol import case


def known(root):
    p = root / "critique-index.json"
    result = (
        {k for sh in json.loads(p.read_text())["shards"] for k in sh["keys"]}
        if p.exists()
        else set()
    )
    return result | {p.stem for p in (root / "events").glob("*.tar")}


def recover_success(root, shard, missing):
    with (
        get(shard["path"], shard["sha256"]) as blob,
        subprocess.Popen(["zstd", "-dc", str(blob)], stdout=subprocess.PIPE) as z,
    ):
        with tarfile.open(fileobj=z.stdout, mode="r|") as outer:
            for item in outer:
                key = Path(item.name).stem
                if key not in missing:
                    continue
                with (
                    tarfile.open(
                        fileobj=io.BytesIO(outer.extractfile(item).read())
                    ) as inner,
                    TemporaryDirectory(dir=root / "staging") as tmp,
                ):
                    inner.extractall(tmp, filter="data")
                    folder = Path(tmp) / key
                    meta = json.loads((folder / "episode.json").read_text())
                    if not meta["replayed"] or not meta["admitted"]:
                        raise ValueError("Unverified source episode")
                    decisions(folder, meta, root / "events" / (key + ".tar"))
        z.stdout.read()
        if z.wait():
            raise RuntimeError("Archive decoder failed")


def recover_failure(root, expected):
    item = case(expected["family"], expected["ordinal"], expected["split"])
    mod, eng, cls = runtime()
    policy = retry_teacher()() if expected["teacher"] == RETRY else cls()
    policy.load()
    env = mod.make_env(eng, item)
    try:
        with TemporaryDirectory(dir=root / "staging") as tmp:
            folder = Path(tmp)
            actual = mod.record(eng, policy, env, item, folder)
            for k in (
                "initial_hash",
                "trajectory_sha256",
                "success",
                "protective_stop",
                "steps",
                "score",
            ):
                if actual[k] != expected[k]:
                    raise ValueError(f"Reproduced {item['seed']} differs in {k}")
            decisions(folder, expected, root / "events" / (str(item["seed"]) + ".tar"))
    finally:
        env.close()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--successes", action="store_true")
    a = p.parse_args()
    root = a.root
    from .protocol import require_active

    require_active(root)
    emitted = known(root)
    if a.successes:
        for shard in index(str(root / "index.json"))["shards"]:
            missing = {str(ep["seed"]) for ep in shard["episodes"]} - emitted
            if missing:
                recover_success(root, shard, missing)
                print("extracted", len(missing), flush=True)
    else:
        for path in sorted((root / "ledger").glob("*.json")):
            ep = json.loads(path.read_text())
            if (
                not ep["success"]
                and ep["steps"]
                and "decision_pairs" not in ep
                and "collector_platform" not in ep
                and path.stem not in emitted
            ):
                recover_failure(root, ep)
                print("verified failure", ep["seed"], flush=True)


if __name__ == "__main__":
    main()
