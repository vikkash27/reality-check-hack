"""Build one Rerun recording from the selected member of an immutable episode shard."""

import argparse
import hashlib
import io
import json
import subprocess
import tarfile
from pathlib import Path

import numpy as np
import rerun as rr
import rerun.blueprint as rrb

from data_pipeline.scale_public.load import get

ROLES = ("wrist", "left", "right")
FIT = "71cd7d2ebd87ca251868572531126a94360fcae76ddce4dae35bb20819a76077"


def catalog(root):
    raw = (root / "stopped/fit-300-index.json").read_bytes()
    if hashlib.sha256(raw).hexdigest() != FIT:
        raise ValueError("Frozen viewer index differs")
    data = json.loads(raw)
    return {ep["seed"]: (ep, sh) for sh in data["shards"] for ep in sh["episodes"]}


def episode_blob(shard, seed):
    with (
        get(shard["path"], shard["sha256"]) as blob,
        subprocess.Popen(
            ["zstd", "-dc", str(blob)],
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
        ) as z,
    ):
        try:
            with tarfile.open(fileobj=z.stdout, mode="r|") as archive:
                for member in archive:
                    if member.name == f"{seed}.tar":
                        return archive.extractfile(member).read()
            raise ValueError("Episode missing from frozen shard")
        finally:
            z.stdout.close()


def write(root, seed, output, thumbnail=None):
    ep, shard = catalog(root)[seed]
    payload = episode_blob(shard, seed)
    with tarfile.open(fileobj=io.BytesIO(payload)) as episode:

        def content(name):
            return episode.extractfile(f"{seed}/{name}").read()

        meta = json.loads(content("episode.json"))
        if any(meta[k] != v for k, v in ep.items()) or not meta["admitted"]:
            raise ValueError("Episode identity mismatch")
        journal = content("trajectory.npz")
        if hashlib.sha256(journal).hexdigest() != ep["trajectory_sha256"]:
            raise ValueError("Journal hash mismatch")
        with np.load(io.BytesIO(journal), allow_pickle=False) as tr:
            measured, applied = tr["state"][:, 6], tr["action"][:, 6]
        n = ep["steps"]
        if measured.shape != (n,) or applied.shape != (n,):
            raise ValueError("Gripper samples do not align with steps")
        rr.init("DEX-11 public episodes", spawn=False)
        rr.save(str(output))
        rr.log(
            "episode",
            rr.TextDocument(
                f"Seed {seed} · {ep['family']} · {'Development' if ep['split'] == 'validation' else 'Training'}\n\n{meta['instruction']}\n\n{ep['room']} · {n} control steps · scored {meta['score']:.2f}"
            ),
            static=True,
        )
        for r in ROLES:
            rr.log(
                "goal/" + r,
                rr.EncodedImage(
                    contents=content(f"goal-{r}.jpg"), media_type="image/jpeg"
                ),
                static=True,
            )
        for call in meta["calls"]:
            t = call["frame"]
            rr.set_time("step", sequence=t)
            rr.set_time("sim_time", duration=t * 0.05)
            for r in ROLES:
                jpg = content(f"{t}-{r}.jpg")
                rr.log(
                    "camera/" + r,
                    rr.EncodedImage(contents=jpg, media_type="image/jpeg"),
                )
                if thumbnail and t == 0 and r == "right":
                    thumbnail.write_bytes(jpg)
        times = np.arange(n, dtype=np.int64)
        axes = [
            rr.TimeColumn("step", sequence=times),
            rr.TimeColumn("sim_time", duration=times * 0.05),
        ]
        for name, samples in (("Measured", measured), ("Commanded", applied)):
            rr.send_columns(
                "gripper/" + name,
                indexes=axes,
                columns=rr.Scalars.columns(scalars=samples),
            )

        def views(base):
            return rrb.Horizontal(
                *[
                    rrb.Spatial2DView(origin=f"{base}/{r}", name=r.title())
                    for r in ROLES
                ],
                name="Current views" if base == "camera" else "Goal views",
            )

        rr.send_blueprint(
            rrb.Blueprint(
                rrb.Vertical(
                    rrb.Tabs(views("camera"), views("goal")),
                    rrb.TimeSeriesView(
                        origin="gripper", name="Gripper opening · 0 closed, 1 open"
                    ),
                    row_shares=[3, 1],
                ),
                collapse_panels=True,
            )
        )
        rr.get_global_data_recording().flush()
        return {
            "seed": seed,
            "family": ep["family"],
            "split": ep["split"],
            "frames_per_camera": len(meta["calls"]),
            "gripper_samples_per_series": n,
            "trajectory_sha256": ep["trajectory_sha256"],
        }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("seed", type=int)
    p.add_argument("output", type=Path)
    p.add_argument("--thumbnail", type=Path)
    a = p.parse_args()
    print(json.dumps(write(a.root, a.seed, a.output, a.thumbnail)), flush=True)
