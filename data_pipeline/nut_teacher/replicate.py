"""Rerun the pinned teacher on the first dual success and compare both complete trajectories."""

import argparse
import json
from pathlib import Path

from .capture import collect
from .common import HERE, SIZES, check_participant, dump, sha


def replicate(root, extern):
    plan = json.loads((HERE / "evidence/panel.json").read_text())
    episodes = json.loads((root / "windows/manifest.json").read_text())["source"][
        "episodes"
    ]
    case = next(
        c
        for c in plan["cases"]
        if all(episodes[f"dex11-{c['seed']}/m{s}"]["admitted"] for s in SIZES)
    )
    seed = case["seed"]
    output = root / f"replicate-{seed}"
    if output.exists():
        raise FileExistsError(output)
    check_participant(extern / "participant")
    collect(
        case, extern=extern, output=output, reserved=set(plan["excluded_reset_hashes"])
    )
    rows = []
    for size in SIZES:
        rel = Path("episodes") / str(seed) / str(size)
        for name in ("episode.json", "trajectory.npz"):
            if sha(root / rel / name) != sha(output / rel / name):
                raise ValueError(f"Teacher rerun diverged for {size}/{name}")
        episode = episodes[f"dex11-{seed}/m{size}"]
        rows.append(
            {
                "size": size,
                "seed": seed,
                "matched_episode_and_journal": True,
                "steps": episode["steps"],
                "trajectory_sha256": episode["trajectory_sha256"],
                "score": episode["score"],
            }
        )
    dump(output / "verified.json", {"replications": rows})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("extern", type=Path)
    replicate(**vars(parser.parse_args()))
