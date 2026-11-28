"""Fit native vs matched mixed-render detectors using an identical optimisation budget."""

import argparse
import json
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from scipy.ndimage import maximum_filter
from torch import nn

from .data import CLASSES, ISAAC, POSITIVE, ROLES, digest, write_json
from .model import bin_ids, features, network

SEED = 20261128
EPOCHS = 8
BATCH = 512
SAMPLES = 96
POSITIVE_IDS = [CLASSES.index(c) for c in POSITIVE]


def read_view(row, variant, role, cache):
    descriptors = row["views"][variant][role]
    base = cache if variant == "native" else ISAAC
    arrays = []
    for modality in ("rgb", "class"):
        item = descriptors[modality]
        path = base / item["path"]
        if digest(path) != item["file_sha256"]:
            raise ValueError(f"Frame digest changed: {path}")
        with Image.open(path) as image:
            arrays.append(np.array(image))
    return tuple(arrays)


def coordinates(mask, rng, repeats):
    part = np.isin(mask, POSITIVE_IDS)
    positives = np.flatnonzero(part)
    near = np.flatnonzero(maximum_filter(part, size=31) & ~part)
    background = np.flatnonzero(~part)
    # Preserve the pixel budget for off-camera targets without inventing positives.
    n_pos = SAMPLES // 4 if positives.size else 0
    n_near = SAMPLES // 4 if near.size else 0
    groups = [
        (positives, n_pos),
        (near, n_near),
        (background, SAMPLES - n_pos - n_near),
    ]
    return np.concatenate(
        [rng.choice(pool, (repeats, n)) for pool, n in groups if n], axis=1
    )


def samples(manifest, cache, mixed):
    rows, labels, hist_bins = [], [], []
    schedule = Counter()
    for parent in manifest["parents"]:
        if parent["fold"] != "train":
            continue
        paired = "warm" in parent["views"]
        repetitions = 18 if paired else 3
        for role_index, role in enumerate(ROLES):
            # Both arms get the same parent/role slots and sample counts. The mixed
            # arm replaces two of three paired slots with their Isaac siblings.
            variants = (
                ("native", "warm", "cool") if paired and mixed else ("native",) * 3
            )
            blocks = {}
            for variant in dict.fromkeys(variants):
                rgb, mask = read_view(parent, variant, role, cache)
                rng = np.random.default_rng([SEED, parent["seed"], role_index])
                indices = coordinates(mask, rng, repetitions)
                flat = indices.ravel()
                xs = features(rgb, flat).reshape(repetitions, SAMPLES, -1)
                ys = np.isin(mask.ravel()[indices], POSITIVE_IDS)
                colors = bin_ids(rgb.reshape(-1, 3)[indices])
                blocks[variant] = xs, ys, colors
            for repeat in range(repetitions):
                variant = variants[repeat % 3]
                xs, ys, colors = blocks[variant]
                rows.append(xs[repeat])
                labels.append(ys[repeat])
                hist_bins.append(colors[repeat])
                schedule[variant] += SAMPLES
    return (
        np.concatenate(rows),
        np.concatenate(labels),
        np.concatenate(hist_bins),
        dict(schedule),
    )


def fit(cache, out):
    out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    manifest = json.loads((cache / "manifest.json").read_text())
    metadata = {
        "seed": SEED,
        "epochs": EPOCHS,
        "batch_size": BATCH,
        "samples_per_slot": SAMPLES,
        "threshold": 0.5,
        "threads": torch.get_num_threads(),
        "models": {},
    }
    for arm in ("native", "mixed"):
        started = time.monotonic()
        xs, ys, colors, schedule = samples(manifest, cache, mixed=arm == "mixed")
        if arm == "native":
            total = np.bincount(colors, minlength=4096)
            pos = np.bincount(colors, weights=ys, minlength=4096)
            # One pseudo-observation from the empirical training prevalence per bin.
            probabilities = (pos + ys.mean()) / (total + 1)
            np.savez_compressed(out / "rgb_histogram.npz", probabilities=probabilities)
        torch.manual_seed(SEED)
        model = network()
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.002, weight_decay=0.001)
        x, y = torch.from_numpy(xs), torch.from_numpy(ys.astype(np.float32))
        shuffle = torch.Generator().manual_seed(SEED)
        updates = 0
        for _ in range(EPOCHS):
            for indices in torch.randperm(len(x), generator=shuffle).split(BATCH):
                optimizer.zero_grad()
                logits = model(x[indices]).flatten()
                loss = nn.functional.binary_cross_entropy_with_logits(
                    logits, y[indices]
                )
                loss.backward()
                optimizer.step()
                updates += 1
        path = out / f"{arm}.pt"
        torch.save(model.state_dict(), path)
        metadata["models"][arm] = {
            "sampled_pixels": len(y),
            "positive_pixels": int(ys.sum()),
            "source_pixels": schedule,
            "updates": updates,
            "sha256": digest(path),
            "fit_including_features_s": time.monotonic() - started,
        }
        print(arm, metadata["models"][arm], flush=True)
    metadata["baseline_sha256"] = digest(out / "rgb_histogram.npz")
    write_json(out / "training.json", metadata)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("weights", type=Path)
    args = parser.parse_args()
    fit(args.cache, args.weights)
