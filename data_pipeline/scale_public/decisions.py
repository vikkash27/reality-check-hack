"""Short paired observations around teacher decisions, independent of imitation eligibility."""

import io
import itertools
import json
import os
import tarfile

import numpy as np

OBJECT_PHASES = {
    "close",
    "lift",
    "retry",
    "transfer",
    "release",
    "open",
    "lower",
    "retreat",
    "recovery_hold",
    "missing",
    "drop",
    "insert",
    "seated",
    "reobserve",
}
ROLES = ("wrist", "left", "right")


def decisions(folder, meta, destination):
    calls = meta["calls"]
    records = []
    for prev, cur in itertools.pairwise(calls):
        stage = cur["phase"]
        if stage == prev["phase"] or stage.split("/")[-1] not in OBJECT_PHASES:
            continue
        records.append(
            {
                "pre": prev["frame"],
                "post": cur["frame"],
                "preceding_intention": prev["phase"],
                "branch_choice": stage,
            }
        )
    if not records and len(calls) >= 2:
        prev, cur = calls[0], calls[-1]
        records.append(
            {
                "pre": prev["frame"],
                "post": cur["frame"],
                "preceding_intention": prev["phase"],
                "branch_choice": cur["phase"],
            }
        )
    # Store distinct decision timestamps once. Full commands link each pair and its later result.
    frames = sorted({r[k] for r in records for k in ("pre", "post")})
    with np.load(folder / "trajectory.npz", allow_pickle=False) as data:
        state = data["state"][frames]
        labels = io.BytesIO()
        np.savez_compressed(
            labels,
            frames=frames,
            state=state,
            action=data["action"],
            requested=data["requested"],
        )
    outcome = {
        k: meta.get(k)
        for k in (
            "success",
            "score",
            "steps",
            "protective_stop",
            "decoys_clear",
            "rejection",
        )
    }
    header = {
        k: meta[k]
        for k in (
            "parent",
            "split",
            "task",
            "seed",
            "initial_hash",
            "instruction",
            "trajectory_sha256",
            "teacher",
        )
    }
    header.update(records=records, outcome=outcome, view_order=ROLES, role="critique")
    if "intervention" in meta:
        header["intervention"] = meta["intervention"]
    destination.parent.mkdir(parents=True, exist_ok=True)
    tmp = destination.with_suffix(".partial")
    with tarfile.open(tmp, "w") as tar:

        def put(name, content):
            item = tarfile.TarInfo(name)
            item.size = len(content)
            tar.addfile(item, io.BytesIO(content))

        put("events.json", json.dumps(header, sort_keys=True).encode())
        put("commands.npz", labels.getvalue())
        if (folder / "intervention.npz").exists():
            tar.add(folder / "intervention.npz", arcname="intervention.npz")
        for r in ROLES:
            for prefix in ["goal", *frames]:
                name = f"{prefix}-{r}.jpg"
                tar.add(folder / name, arcname=name)
    os.replace(tmp, destination)
    return len(records)
