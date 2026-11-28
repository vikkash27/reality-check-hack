"""Consume only the six verified archived training parents named by the coordinator."""

import argparse
from hashlib import sha256
import io
import json
from pathlib import Path
import shutil
import subprocess
import tarfile

import numpy as np

SHARD = "54f3ee6cec9cd96811085c4025de5d8ff22b158ff64667027caa1340411abc34"
DEV = {23731303, 31200184}
PARENTS = {23731297, 23781223, 23731301, 23731303, 23681254, 31200184}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("shard", type=Path)
    parser.add_argument("prefixes", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    with args.shard.open("rb") as file:
        if __import__("hashlib").file_digest(file, "sha256").hexdigest() != SHARD:
            raise ValueError("Archived shard provenance mismatch")
    shutil.copytree(args.prefixes, args.output)
    original = json.loads((args.output / "manifest.json").read_text())
    records = []
    process = subprocess.Popen(["zstd", "-dc", str(args.shard)], stdout=subprocess.PIPE)
    found = set()
    try:
        with tarfile.open(fileobj=process.stdout, mode="r|") as outer:
            for member in outer:
                if not member.isfile():
                    continue
                with tarfile.open(
                    fileobj=io.BytesIO(outer.extractfile(member).read())
                ) as inner:
                    ep_path = next(
                        p for p in inner.getnames() if p.endswith("episode.json")
                    )
                    ep = json.load(inner.extractfile(ep_path))
                    seed = ep["seed"]
                    if seed not in PARENTS:
                        raise ValueError("Unexpected parent in frozen subset")
                    if (
                        ep["split"] != "train"
                        or not all(
                            ep[k]
                            for k in ("success", "admitted", "replayed", "decoys_clear")
                        )
                        or ep["protective_stop"]
                    ):
                        raise ValueError("Unadmitted trajectory")
                    trace_path = ep_path.replace("episode.json", "trajectory.npz")
                    trace = inner.extractfile(trace_path).read()
                    if sha256(trace).hexdigest() != ep["trajectory_sha256"]:
                        raise ValueError("Trajectory changed")
                    arrays = np.load(io.BytesIO(trace), allow_pickle=False)
                    actions = arrays["action"]
                    state = arrays["state"]
                    targets = arrays["target"]
                    np.testing.assert_allclose(
                        np.diff(targets, axis=0), actions[:, :6], atol=2e-10
                    )
                    valid = [
                        row for row in ep["calls"] if row["frame"] + 16 <= len(actions)
                    ]
                    # Up to three distinct observation times from every recorded teacher phase.
                    groups = {}
                    for row in valid:
                        groups.setdefault(row["phase"], []).append(row)
                    selected = []
                    for phase, rows in groups.items():
                        for i in sorted({0, len(rows) // 2, len(rows) - 1}):
                            selected.append(rows[i])
                    partition = "dev" if seed in DEV else "train"
                    for call in selected:
                        frame = call["frame"]
                        folder = args.output / partition / f"{seed}-{frame}"
                        folder.mkdir()
                        for purpose in ("images", "goal"):
                            for view in ("wrist", "left", "right"):
                                filename = (
                                    f"{frame}-{view}.jpg"
                                    if purpose == "images"
                                    else f"goal-{view}.jpg"
                                )
                                path = ep_path.replace("episode.json", filename)
                                (folder / f"{purpose}-{view}.jpg").write_bytes(
                                    inner.extractfile(path).read()
                                )
                        sample = dict(
                            instruction=ep["instruction"],
                            proprio=dict(
                                joint_pos=state[frame, :6].tolist(),
                                gripper=float(state[frame, 6]),
                            ),
                            seed=seed,
                            success=True,
                            frame=frame,
                            phase=call["phase"],
                            job=ep["family"],
                            partition=partition,
                            actions=actions[frame : frame + 16].tolist(),
                            source_shard=SHARD,
                            source_episode_sha256=sha256(
                                inner.extractfile(ep_path).read()
                            ).hexdigest(),
                            source_npz_sha256=ep["trajectory_sha256"],
                        )
                        (folder / "sample.json").write_text(
                            json.dumps(sample, indent=2) + "\n"
                        )
                        records.append(
                            dict(
                                parent=seed,
                                partition=partition,
                                frame=frame,
                                phase=call["phase"],
                                job=ep["family"],
                            )
                        )
                    found.add(seed)
        process.wait()
    finally:
        if process.poll() is None:
            process.terminate()
    if found != PARENTS:
        raise ValueError("Missing archived parent")
    manifest = dict(
        horizon=16,
        rows=original["rows"] + records,
        archive=SHARD,
        archive_parents=sorted(found),
        archive_dev_parents=sorted(DEV),
        source_membership_index_sha256="71cd7d2ebd87ca251868572531126a94360fcae76ddce4dae35bb20819a76077",
        note="Archived selected training parents only; dev is an internal grouped fit diagnostic. No sealed validation used.",
    )
    (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(
        "SAMPLES",
        len(manifest["rows"]),
        "ARCHIVED",
        len(records),
        "PARENTS",
        len({r["parent"] for r in manifest["rows"]}),
        flush=True,
    )


if __name__ == "__main__":
    main()
