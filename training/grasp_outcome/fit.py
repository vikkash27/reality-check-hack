"""Fit both controls to identical, independently labelled, first-attempt pairs."""

import argparse
from pathlib import Path

from .common import cases, digest, encoded
from .dataset import load_row, pair_packets
from .model import NAMES, features, fit, probability


def collect(root, split):
    rows = []
    for seed, _, condition in cases(split):
        folder, row = load_row(root, split, "handcrafted", seed, condition)
        for pair in row["pairs"]:
            if pair["attempt"] == 1:
                pre, post = pair_packets(folder, pair)
                rows.append(
                    {
                        "seed": seed,
                        "condition": condition,
                        "label": pair["acquired"],
                        "pair_sha256": pair["pair_sha256"],
                        "x": features(pre, post),
                    }
                )
    return rows


def train(root, out):
    out.mkdir(parents=True, exist_ok=False)
    training = collect(root, "train")
    y = [r["label"] for r in training]
    model = {
        "names": NAMES,
        "train_pairs_sha256": digest(encoded([r["pair_sha256"] for r in training])),
    }
    for key, size in (("paired", len(NAMES)), ("opening_only", 1)):
        model[key] = fit([r["x"][:size] for r in training], y)
    (out / "model.json").write_bytes(encoded(model))
    measurements = []
    for split, rows in (
        ("train", training),
        ("validation", collect(root, "validation")),
    ):
        for r in rows:
            measurements.append(
                dict(
                    split=split,
                    **{k: v for k, v in r.items() if k != "x"},
                    paired_p=probability(model["paired"], r["x"]),
                    opening_p=probability(model["opening_only"], r["x"][:1]),
                )
            )
    (out / "controls.json").write_bytes(encoded(measurements))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    train(a.root, a.output)
