"""Fit from training parents only, then score source, pose, state and goal interventions."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from .readout import CachedMaps, Head, features, fit, select
from .scenes import SIZES, observation


def rows(root, split):
    return json.loads((root / (split + ".json")).read_text())["rows"]


def matched(xy, row):
    distances = {k: np.linalg.norm(np.asarray(xy) - v["xy"]) for k, v in row["parts"].items()}
    key = min(distances, key=distances.get)
    return key if distances[key] < .035 else None


def train(root, maps, path):
    import kit_choice as kit
    from fastener_goals import grounding
    cache = CachedMaps(maps)
    params = {}
    all_rows = rows(root, "train")
    for size in SIZES:
        inputs = {"source": [], "flat": []}
        targets = {"source": [], "flat": []}
        for row in all_rows:
            if row["size"] != size:
                continue
            obs = observation(root, row)
            inv, _ = grounding.inventory(obs, outlines=kit.kit_models())
            feat = features(obs, inv, cache)
            for c, x in zip(inv, feat):
                key = matched(c.xy, row)
                source = key == f"m{size}"
                inputs["source"].append(x)
                targets["source"].append(float(source))
                if source:
                    inputs["flat"].append(x)
                    targets["flat"].append(float(row["parts"][key]["flat"]))
        for field in inputs:
            if set(targets[field]) != {0., 1.}:
                raise ValueError(f"missing supervised class {size}/{field}")
            values = fit(inputs[field], targets[field])
            params.update({f"{key}{size}_{field}": v for key, v in
                           zip(("mu", "std", "w", "b"), values)})
    if path.exists():
        raise FileExistsError(path)
    np.savez(path, **params)


def score(root, split, mode, head_path=None, maps=None):
    import kit_choice as kit
    from fastener_goals import grounding
    data = rows(root, split)
    peers = {(r["parent"], r["size"]): r for r in data}
    training = rows(root, "train")
    prior = {}
    for size in SIZES:
        objs = [r["parts"][f"m{size}"] for r in training if r["size"] == size]
        prior[size] = np.mean([p["xy"] for p in objs], axis=0), np.mean([p["flat"] for p in objs]) >= .5
    head = Head(head_path) if head_path else None
    cache = CachedMaps(maps) if maps else None
    records = []
    for row in data:
        seed, size = row["parent"], row["size"]
        obs = observation(root, row)
        other = observation(root, peers[seed, 60 - size])
        target = f"m{size}"
        inv, _ = grounding.inventory(obs, outlines=kit.kit_models())
        chance = sum(matched(c.xy, row) == target for c in inv) / max(len(inv), 1)
        nearest = matched(prior[size][0], row)
        for swap in ("none", "instruction", "goal", "both"):
            packet = obs.copy()
            if swap in ("goal", "both"):
                packet["goal"] = other["goal"]
            if swap in ("instruction", "both"):
                packet["instruction"] = other["instruction"]
            selector = kit.request(packet["instruction"])
            if mode == "disabled":
                places, _, reason = kit.nut_placement(packet, selector)
            else:
                places, _, reason = select(packet, selector, mode, head, cache)
            name = matched(places[0].part["xy"], row) if places else None
            flat = (places[0].part["pose"] == "lying") if places else None
            records.append(dict(parent=seed, size=size, swap=swap, source=name,
                proposed=bool(places), reason=reason, correct=name == target,
                correct_posture=name == target and flat == row["parts"][target]["flat"],
                flat=flat, target_flat=row["parts"][target]["flat"], chance=chance,
                state_correct=nearest == target,
                state_joint=bool(nearest == target and prior[size][1] == row["parts"][target]["flat"])))
    return records


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("action", choices=("train", "score"))
    cli.add_argument("dataset", type=Path)
    cli.add_argument("--maps", type=Path)
    cli.add_argument("--head", type=Path)
    cli.add_argument("--split", choices=("train", "val", "test"))
    cli.add_argument("--mode", choices=("rgb", "disabled", "flux", "zero"))
    cli.add_argument("--output", type=Path)
    a = cli.parse_args()
    cv2.setNumThreads(1)
    if a.action == "train":
        train(a.dataset, a.maps, a.head)
    else:
        with a.output.open("x") as f:
            json.dump(score(a.dataset, a.split, a.mode, a.head, a.maps), f, indent=2)
