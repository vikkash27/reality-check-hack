"""Parent-held-out comparison, conformal error radii and selection accounting."""

import argparse
import hashlib
import json
import math
import time
from pathlib import Path

import numpy as np

from .frames import ROLES, digest
from .head import Detector, locate, rgb_grid


def assigned_folds(rows):
    parents = {r["parent"] for r in rows if r["split"] == "train"}
    ranked = sorted(parents, key=lambda s: hashlib.sha256(s.encode()).digest())
    return {parent: i % 5 for i, parent in enumerate(ranked)}


def conformal(radii):
    values = sorted(radii)
    k = math.ceil(0.90 * (len(values) + 1))
    if k > len(values) or not np.isfinite(values).all():
        raise ValueError("Insufficient finite calibration parents")
    return float(values[k - 1])


def load_rows(root):
    rows = []
    for platform in ("mac", "linux"):
        rows.extend(json.loads((root / f"labels-{platform}.json").read_bytes()))
    rows.sort(key=lambda r: (r["seed"], r["frame"]))
    keys = {(r["seed"], r["stage"]) for r in rows}
    if (
        len(keys) != 210
        or len(rows) != 210
        or len(assigned_folds(rows)) != 101
        or len({r["seed"] for r in rows}) != 105
    ):
        raise ValueError("Incomplete or overlapping pairs")
    return rows


def load_features(rows, root, mode):
    if mode == "rgb":
        return np.stack(
            [
                [
                    rgb_grid(
                        (
                            root
                            / "samples"
                            / str(r["seed"])
                            / f"{r['frame']}-{role}.jpg"
                        ).read_bytes()
                    )
                    for role in ROLES
                ]
                for r in rows
            ]
        )
    with np.load(root / f"{mode}.npz", allow_pickle=False) as bank:
        grids = np.stack([bank[f"{r['seed']}_{r['frame']}"] for r in rows])
    expected = (3, 12, 20, 96) if mode == "native" else (3, 5, 6, 96)
    if grids.shape[1:] != expected or not np.isfinite(grids).all():
        raise ValueError("Unexpected encoder grid")
    return grids


def predict(rows, root, mode):
    grids = load_features(rows, root, mode)
    folds = assigned_folds(rows)
    ids = np.array([folds.get(r["parent"], -1) for r in rows])
    pixels = np.array(
        [[v if v is not None else [np.nan, np.nan] for v in r["pixels"]] for r in rows]
    )
    records = []
    for held in [0, 1, 2, 3, 4, -1]:
        cal = (held + 1) % 5
        fit = (ids >= 0) & (ids != held) & (ids != cal)
        train = grids[fit]
        detectors = [Detector.fit(train[:, i], pixels[fit, i]) for i in range(3)]
        del train
        for zero in [False, True] if mode == "native" else [False]:
            scored = []
            for idx in np.flatnonzero((ids == cal) | (ids == held)):
                row = rows[idx]
                start = time.perf_counter()
                grid = grids[idx]
                offset, peaks = locate(
                    detectors,
                    np.zeros_like(grid) if zero else grid,
                    row["ee"],
                    row["quat"],
                )
                elapsed = time.perf_counter() - start
                in_view = ((pixels[idx] >= [0, 0]) & (pixels[idx] < [640, 360])).all(
                    axis=1
                )
                errors = np.linalg.norm(peaks - pixels[idx], axis=1)
                scored.append(
                    {
                        "index": int(idx),
                        "parent": row["parent"],
                        "stage": row["stage"],
                        "split": row["split"],
                        "posture": row["posture"],
                        "room": row["room"],
                        "model": "zero" if zero else mode,
                        "held": held,
                        "matched": row["registration_matched"],
                        "wrist_matched": row["wrist_matched"],
                        "offset_mm": offset.tolist(),
                        "error_mm": float(np.linalg.norm(offset - row["offset_mm"])),
                        "pixel_errors": [
                            float(e) if vis else None for e, vis in zip(errors, in_view)
                        ],
                        "readout_ms": 1000 * elapsed,
                    }
                )
            cal_scores = {}
            for r in scored:
                if ids[r["index"]] == cal:
                    parent = r["parent"]
                    cal_scores[parent] = max(r["error_mm"], cal_scores.get(parent, 0))
            radius = conformal(cal_scores.values())
            records.extend(
                dict(r, radius_mm=radius) for r in scored if ids[r["index"]] == held
            )
    return records


def describe(rows):
    if not rows:
        return {"rows": 0}

    def quant(name):
        return [
            round(float(x), 3)
            for x in np.percentile([r[name] for r in rows], [50, 90, 95])
        ]

    result = {
        "rows": len(rows),
        "parents": len({r["parent"] for r in rows}),
        "error_mm_p50_p90_p95": quant("error_mm"),
        "within_8mm": sum(r["error_mm"] <= 8 for r in rows),
    }
    if "radius_mm" in rows[0]:
        parents = {}
        for r in rows:
            p = r["parent"]
            parents[p] = parents.get(p, True) and r["error_mm"] <= r["radius_mm"]
        result.update(
            covered_parents=sum(parents.values()),
            radius_mm_by_fold={r["held"]: round(r["radius_mm"], 3) for r in rows},
            readout_ms_p50_p90_p95=quant("readout_ms"),
        )
        px = {}
        for i, role in enumerate(ROLES):
            vals = [
                r["pixel_errors"][i] for r in rows if r["pixel_errors"][i] is not None
            ]
            px[role] = {
                "visible": len(vals),
                "median_px": round(float(np.median(vals)), 3) if vals else None,
            }
        result["target_pixel_error"] = px
    return result


def report(rows, records):
    for i, r in enumerate(rows):
        for name, key in (("rigid", "classic_offset_mm"), ("wrist", "wrist_offset_mm")):
            if r[key] is not None:
                records.append(
                    {
                        "index": i,
                        "parent": r["parent"],
                        "stage": r["stage"],
                        "posture": r["posture"],
                        "room": r["room"],
                        "split": r["split"],
                        "model": name,
                        "matched": r["registration_matched"],
                        "wrist_matched": r["wrist_matched"],
                        "error_mm": float(
                            np.linalg.norm(np.array(r[key]) - r["offset_mm"])
                        ),
                    }
                )
    rigid = {r["index"]: r["error_mm"] for r in records if r["model"] == "rigid"}
    results = {}
    for model in sorted({r["model"] for r in records}):
        results[model] = {}
        for split in ("train", "validation"):
            sel = [r for r in records if r["model"] == model and r["split"] == split]
            groups = {
                "all": sel,
                "early": [r for r in sel if r["stage"] == "early"],
                "late": [r for r in sel if r["stage"] == "late"],
                "registered": [r for r in sel if r["matched"]],
                "unresolved_registration": [r for r in sel if not r["matched"]],
                "wrist_match": [r for r in sel if r["wrist_matched"]],
                "unresolved_wrist": [r for r in sel if not r["wrist_matched"]],
            }
            for key in ("posture", "room"):
                for val in sorted({r[key] for r in sel}):
                    groups[val] = [r for r in sel if r[key] == val]
            results[model][split] = {k: describe(v) for k, v in groups.items()}
            if model not in {"rigid", "wrist"}:
                paired = [
                    (rigid[r["index"]], r["error_mm"])
                    for r in sel
                    if r["index"] in rigid
                ]
                results[model][split]["hypothetical_substitution"] = {
                    "available_frames": len(paired),
                    "rigid_within_8mm": sum(a <= 8 for a, b in paired),
                    "would_lose_8mm_accuracy": sum(a <= 8 < b for a, b in paired),
                    "would_gain_8mm_accuracy": sum(b <= 8 < a for a, b in paired),
                }
    return results


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("mode", choices=["native", "rgb", "coarse", "report"])
    a = p.parse_args()
    rows = load_rows(a.root)
    if a.mode == "report":
        records = []
        for path in sorted(a.root.glob("predictions-*.json")):
            records.extend(json.loads(path.read_bytes()))
        output = report(rows, records)
        path = a.root / "summary.json"
    else:
        output = predict(rows, a.root, a.mode)
        path = a.root / f"predictions-{a.mode}.json"
    path.write_text(json.dumps(output, indent=2, allow_nan=False) + "\n")
    print(path, digest(path))
