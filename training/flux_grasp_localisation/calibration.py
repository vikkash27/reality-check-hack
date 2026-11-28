"""Offline oracle diagnostic to measure error due to nominal multi-camera calibration."""

import argparse
import json
from pathlib import Path

import numpy as np

from .head import fixed_cameras
from .score import load_rows


def triangulate(row):
    from kinematics import wrist_camera

    wrist = wrist_camera({"ee_pos": np.asarray(row["ee"]), "ee_quat": row["quat"]})
    lhs = np.zeros((3, 3))
    rhs = np.zeros(3)
    count = 0
    for pixel, (eye, axes, focal) in zip(
        row["pixels"], (wrist, *fixed_cameras()), strict=True
    ):
        if pixel is None:
            continue
        u, v = pixel
        if not (0 <= u < 640 and 0 <= v < 360):
            continue
        ray = axes @ np.array([(u - 319.5) / focal, (179.5 - v) / focal, 1])
        proj = np.eye(3) - np.outer(ray, ray) / np.dot(ray, ray)
        lhs += proj
        rhs += proj @ eye
        count += 1
    if count < 2:
        return None
    point = np.linalg.solve(lhs, rhs)
    return float(np.linalg.norm((point[:2] - row["ee"][:2]) * 1000 - row["offset_mm"]))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    a = p.parse_args()
    rows = load_rows(a.root)
    stats = {}
    for split in ("train", "validation"):
        errors = [triangulate(r) for r in rows if r["split"] == split]
        values = np.array([x for x in errors if x is not None])
        stats[split] = {
            "rows": len(values),
            "within_8mm": int((values <= 8).sum()),
            "error_mm_p50_p90_p95": np.percentile(values, [50, 90, 95]).tolist(),
        }
    (a.root / "calibration.json").write_text(json.dumps(stats, indent=2) + "\n")
    print(stats)
