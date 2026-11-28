"""Measure frozen weights on native test parents. Inputs are 640x360 RGB only."""

import argparse
import json
import platform
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import PIL
import scipy
import torch
from scipy import ndimage

from .data import CLASSES, POSITIVE, ROLES, digest, write_json
from .fit import read_view
from .model import features, load_model, predict

MIN_AREA = 12
MATCH_IOU = 0.25


def components(mask, labels):
    """Separate visible regions by target class, then by 8-connectivity."""
    regions = np.zeros(mask.shape, np.int32)
    info = []
    for class_id in labels:
        local, n = ndimage.label(mask == class_id, structure=np.ones((3, 3), int))
        if n == 0:
            continue
        areas = np.bincount(local.ravel(), minlength=n + 1)
        kept = np.flatnonzero(areas[1:] >= MIN_AREA) + 1
        remap = np.zeros(n + 1, np.int32)
        remap[kept] = np.arange(len(info) + 1, len(info) + len(kept) + 1)
        active = remap[local]
        regions[active > 0] = active[active > 0]
        if len(kept):
            centres = ndimage.center_of_mass(mask == class_id, local, kept)
            for k, (y, x) in zip(kept, centres):
                info.append(
                    {
                        "label": int(class_id),
                        "area": int(areas[k]),
                        "xy": [float(x), float(y)],
                    }
                )
    return regions, info


def measure(pred, truth):
    labels = [CLASSES.index(c) for c in POSITIVE]
    gt, targets = components(truth, labels)
    pd, proposals = components(pred, [True])
    shared = (gt > 0) & (pd > 0)
    pairs, counts = np.unique(
        np.column_stack((gt[shared], pd[shared])), axis=0, return_counts=True
    )
    candidates = []
    for (i, j), intersection in zip(pairs, counts):
        i, j = int(i) - 1, int(j) - 1
        iou = intersection / (targets[i]["area"] + proposals[j]["area"] - intersection)
        if iou >= MATCH_IOU:
            candidates.append((float(iou), i, j))
    matches = {}
    used = set()
    for iou, i, j in sorted(candidates, reverse=True):
        if i in matches or j in used:
            continue
        used.add(j)
        error = np.linalg.norm(np.subtract(targets[i]["xy"], proposals[j]["xy"]))
        matches[i] = {"iou": iou, "centroid_error_px": float(error)}
    for i, target in enumerate(targets):
        target["class"] = CLASSES[target.pop("label")]
        target["match"] = matches.get(i)
    foreground = np.isin(truth, labels)
    return {
        "targets": targets,
        "proposals": len(proposals),
        "matched": len(matches),
        "intersection": int((foreground & pred).sum()),
        "union": int((foreground | pred).sum()),
    }


def ratio(a, b):
    return a / b if b else None


def summary(rows):
    targets = sum(len(r["targets"]) for r in rows)
    predicted = sum(r["proposals"] for r in rows)
    matched = sum(r["matched"] for r in rows)
    errors = [
        t["match"]["centroid_error_px"]
        for r in rows
        for t in r["targets"]
        if t["match"]
    ]
    return {
        "views": len(rows),
        "targets": targets,
        "proposals": predicted,
        "matched": matched,
        "missed": targets - matched,
        "false_positives": predicted - matched,
        "recall": ratio(matched, targets),
        "precision": ratio(matched, predicted),
        "part_f1": ratio(2 * matched, targets + predicted),
        "centroid_median_px": float(np.median(errors)) if errors else None,
        "pixel_iou": ratio(
            sum(r["intersection"] for r in rows), sum(r["union"] for r in rows)
        ),
    }


def score(cache, weights, out):
    out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(2)
    started = time.monotonic()
    manifest = json.loads((cache / "manifest.json").read_text())
    train = json.loads((weights / "training.json").read_text())
    paths = {
        "histogram": weights / "rgb_histogram.npz",
        "native": weights / "native.pt",
        "mixed": weights / "mixed.pt",
    }
    checksums = {k: digest(v) for k, v in paths.items()}
    if checksums != {
        k: train["baseline_sha256"]
        if k == "histogram"
        else train["models"][k]["sha256"]
        for k in paths
    }:
        raise ValueError("Checkpoint digest mismatch")
    models = {k: load_model(p) for k, p in paths.items()}
    all_rows = []
    for parent in manifest["parents"]:
        if parent["fold"] != "test":
            continue
        if parent["catalog_split"] == "final" or set(parent["views"]) != {"native"}:
            raise ValueError(parent["parent"])
        for role in ROLES:
            rgb, truth = read_view(parent, "native", role, cache)
            prepared = features(rgb)
            for arm, model in models.items():
                result = measure(predict(model, rgb, prepared), truth)
                all_rows.append(
                    dict(
                        model=arm,
                        role=role,
                        parent=parent["parent"],
                        source=parent["source"],
                        family=parent["family"],
                        shape=parent["shape"],
                        **result,
                    )
                )
    groups = defaultdict(list)
    for r in all_rows:
        view = "wrist" if r["role"] == "wrist" else "side"
        for key in (
            "all",
            r["role"],
            r["source"],
            r["family"],
            r["shape"],
            f"{r['source']}/{view}",
            f"{r['family']}/{view}",
        ):
            groups[r["model"], key].append(r)
        if view == "side":
            groups[r["model"], "side"].append(r)
    # Cluster at the parent level, preserving all views in each paired resample.
    by_parent = {arm: defaultdict(list) for arm in ("mixed", "native")}
    for row in all_rows:
        if row["model"] in by_parent:
            by_parent[row["model"]][row["parent"]].append(row)
    parents = sorted(by_parent["native"])
    rng = np.random.default_rng(20261128)
    picks = rng.integers(len(parents), size=(4000, len(parents)))
    scores = {}
    for arm in by_parent:
        stats = [summary(by_parent[arm][p]) for p in parents]
        counts = np.array(
            [[s["matched"], s["targets"], s["proposals"]] for s in stats]
        )[picks].sum(axis=1)
        scores[arm] = 2 * counts[:, 0] / (counts[:, 1] + counts[:, 2])
    results = {
        arm: {k: summary(v) for (a, k), v in groups.items() if a == arm}
        for arm in models
    }
    write_json(out / "frames.json", all_rows)
    write_json(
        out / "metrics.json",
        {
            "models": results,
            "matched_iou_at_least": MATCH_IOU,
            "min_region_pixels": MIN_AREA,
            "results_sha256": digest(out / "frames.json"),
            "manifest_sha256": digest(cache / "manifest.json"),
            "model_sha256": checksums,
            "mixed_minus_native_f1_parent_bootstrap_95": np.percentile(
                scores["mixed"] - scores["native"], [2.5, 97.5]
            ).tolist(),
            "runtime": {
                "python": platform.python_version(),
                "torch": torch.__version__,
                "numpy": np.__version__,
                "scipy": scipy.__version__,
                "pillow": PIL.__version__,
                "hardware": platform.machine(),
                "score_seconds": time.monotonic() - started,
            },
        },
    )
    for arm, result in results.items():
        print(arm, result["all"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("weights", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    score(args.cache, args.weights, args.output)
