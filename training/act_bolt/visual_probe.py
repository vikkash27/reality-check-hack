"""Post-selection validation probe. Exchange current RGB between disjoint parents."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from .model import restore


@torch.inference_mode()
def probe(weights, windows):
    model, transform = restore(weights, "cpu")
    frozen = json.loads(Path(__file__).with_name("parents.json").read_text())[
        "validation"
    ]
    tensors = {key: [] for key in ("images", "state", "action", "seeds")}
    for parent in frozen:
        seed = int(parent.split(":")[1])
        with np.load(windows / f"{seed}.npz", allow_pickle=False) as z:
            if not np.all(z["seeds"] == seed):
                raise ValueError("Crossed parent")
            for k in tensors:
                tensors[k].append(torch.from_numpy(z[k]))
    data = {k: torch.cat(v) for k, v in tensors.items()}
    # A common cyclic offset preserves every camera triplet and its marginal distribution.
    seeds = data["seeds"]
    n = len(seeds)
    shift = int(seeds.unique(return_counts=True)[1].max())
    exchanged = torch.arange(n).roll(shift)
    if (seeds[exchanged] == seeds).any():
        raise ValueError("Unmatched parent exchange")
    result = {}
    for label, perm in [("aligned", torch.arange(n)), ("exchanged", exchanged)]:
        errors = []
        for idx in torch.arange(n).split(8):
            batch = transform.batch(data["images"][perm[idx]], data["state"][idx])
            errors.append((transform.predict(model, batch) - data["action"][idx]).abs())
        errors = torch.cat(errors)
        parents = {}
        for seed in seeds.unique():
            delta = errors[seeds == seed]
            parents[int(seed)] = {
                "standardized_mae": float((delta / transform.action_std).mean()),
                "joint_mae_rad": float(delta[..., :6].mean()),
                "gripper_mae": float(delta[..., 6].mean()),
            }
        result[label] = {
            "parents": parents,
            "mean": {
                k: float(np.mean([v[k] for v in parents.values()]))
                for k in next(iter(parents.values()))
            },
        }
    print(
        json.dumps(
            {
                "model_sha256": json.loads((weights / "export.json").read_text())[
                    "model_sha256"
                ],
                "windows": n,
                "cyclic_offset": shift,
                "results": result,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("weights", type=Path)
    parser.add_argument("windows", type=Path)
    probe(**vars(parser.parse_args()))
