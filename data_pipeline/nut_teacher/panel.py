"""Freeze layout specs and exclusion fingerprints before running the teacher."""

import argparse
import json
import re
from collections import Counter
from pathlib import Path

from data_pipeline.sim.seeds import check_seed

from .common import (
    BACKBONE,
    BASE,
    PACK,
    REPO,
    SEEDS,
    SIZES,
    TEACHER,
    dump,
    external,
    sha,
)


def identities(value, seeds, states):
    if isinstance(value, list):
        for item in value:
            identities(item, seeds, states)
    if isinstance(value, dict):
        for key, item in value.items():
            if key in ("seed", "parent", "layout_seed") and type(item) is int:
                seeds.add(item)
            if key == "seeds" and isinstance(item, list):
                seeds.update(v for v in item if type(v) is int)
            if key == "parent" and isinstance(item, str) and re.search(r":\d+$", item):
                seeds.add(int(item.rsplit(":", 1)[1]))
            if (
                key
                in (
                    "initial_hash",
                    "initial_state",
                    "state",
                    "initial_physics",
                    "reset_hash",
                )
                and isinstance(item, str)
                and re.fullmatch("[0-9a-f]{64}", item)
            ):
                states.add(item)
            if isinstance(item, (list, dict)):
                identities(item, seeds, states)


def freeze(extern, shared, historical, output):
    if output.exists():
        raise FileExistsError(output)
    scenes = external(extern, "scenes")
    seeds, states, sources = set(), set(), {}
    # Extract identities only. No reserved layout is instantiated or scored.
    files = {
        f"teacher/{split}": historical / f"{split}.json" for split in scenes.SPLITS
    }
    for name in (
        "flux-lead-eval/sealed-kit/challenger.json",
        "flux-lead-eval/exact-integrated.json",
        "flux-lead-eval/fresh-fastener-pairs.json",
        "flux-lead-eval/m24-visual/record.json",
        "flux-lead-data/pilot100/initial-layouts.json",
        "flux-lead-data/size-pilot/initial-layouts.json",
        "flux-lead-data/windows-v1/manifest.json",
    ):
        files[name] = shared / name
    for base in ("configs", "evaluation", "training"):
        for p in (REPO / base).rglob("*.json"):
            files[str(p.relative_to(REPO))] = p
    for label, path in sorted(files.items()):
        prior_seeds, prior_states = set(), set()
        identities(json.loads(path.read_text()), prior_seeds, prior_states)
        if label.startswith("teacher/"):
            split = label.split("/")[1]
            if prior_seeds != set(scenes.SPLITS[split]) or len(prior_states) != len(
                prior_seeds
            ):
                raise ValueError(f"Incomplete exclusion set for {label}")
        if prior_seeds or prior_states:
            sources[label] = {
                "sha256": sha(path),
                "seeds": len(prior_seeds),
                "states": len(prior_states),
            }
        seeds.update(prior_seeds)
        states.update(prior_states)
    if set(SEEDS) & seeds:
        raise ValueError("Previously used seeds")
    cases = []
    for seed in SEEDS:
        check_seed(seed)
        cases.append(
            {
                "seed": seed,
                "split": "train",
                "room": scenes.room(seed),
                "specs": {str(s): scenes.description(seed, s) for s in SIZES},
            }
        )
    if set(Counter(c["room"] for c in cases).values()) != {6}:
        raise ValueError("Unbalanced room panel")
    dump(
        output,
        {
            "base": BASE,
            "teacher": TEACHER,
            "backbone": BACKBONE,
            "pack": PACK,
            "cases": cases,
            "sources": sources,
            "excluded_seed_ids": sorted(seeds),
            "excluded_reset_hashes": sorted(states),
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("extern", "shared", "historical", "output"):
        parser.add_argument(arg, type=Path)
    freeze(**vars(parser.parse_args()))
