"""Package verified original t0 windows without replaying action trajectories."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import shutil

import numpy as np


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--parents", nargs="+", type=int)
    args = parser.parse_args()
    files = sorted(args.source.glob("*/first-success-window.json"))
    groups = {}
    for file in files:
        sample = json.loads(file.read_text())
        if args.parents and sample["seed"] not in args.parents:
            continue
        episode = json.loads((file.parent / "episode.json").read_text())
        if sample["success"] and episode["case"]["split"] == "train":
            groups.setdefault(episode["case"]["job"], []).append(file)
    rows = []
    args.output.mkdir(parents=True, exist_ok=False)
    for job, group in sorted(groups.items()):
        for index, file in enumerate(group):
            split = "dev" if index == len(group) - 1 else "train"
            sample = json.loads(file.read_text())
            arrays = np.load(file.with_suffix(".npz"), allow_pickle=False)
            actions = arrays["action"][:16]
            if actions.shape != (16, 7) or not np.isfinite(actions).all():
                raise ValueError(f"Invalid target actions in {file}")
            if abs(actions[:, :6]).max() > 0.050001:
                raise ValueError(f"Joint action exceeds boundary in {file}")
            if actions[:, 6].min() < 0 or actions[:, 6].max() > 1:
                raise ValueError(f"Gripper action exceeds boundary in {file}")
            destination = args.output / split / str(sample["seed"])
            destination.mkdir(parents=True)
            sample.update(
                actions=actions.tolist(),
                job=job,
                partition=split,
                source_sample_sha256=sha256(file.read_bytes()).hexdigest(),
                source_npz_sha256=sha256(
                    file.with_suffix(".npz").read_bytes()
                ).hexdigest(),
            )
            (destination / "sample.json").write_text(
                json.dumps(sample, indent=2) + "\n"
            )
            for phase in ("images", "goal"):
                for view in ("wrist", "left", "right"):
                    name = f"{phase}-{view}.jpg"
                    shutil.copyfile(file.parent / name, destination / name)
            rows.append(dict(parent=sample["seed"], job=job, partition=split, frame=0))
    manifest = dict(
        rows=rows,
        horizon=16,
        true_successful_parent_count=len(rows),
        note="Upstream training parents only. Last successful parent per task held out for fit diagnostic.",
    )
    (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest))


if __name__ == "__main__":
    main()
