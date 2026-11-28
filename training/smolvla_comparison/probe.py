"""Fixed-noise goal intervention and null controls on the six validation windows."""

import argparse
import json
import tarfile
import tempfile
from pathlib import Path

import numpy as np
from fit import PANEL
from model import CAMERAS, digest, image_tiles, predict, restore


def run(assets, export, panel, out):
    if digest(panel) != PANEL:
        raise ValueError("wrong test panel")
    model, stats = restore(assets, export, "cpu")
    results = []
    with tempfile.TemporaryDirectory() as temp, tarfile.open(panel) as archive:
        root = Path(temp)
        archive.extractall(root, filter="data")
        rows = json.loads((root / "manifest.json").read_bytes())["windows"]
        for row in rows:
            if row["split"] != "validation":
                continue
            with np.load(root / row["file"]) as archive_np:
                arr = dict(archive_np)

            def infer(arr, instruction):
                return predict(
                    model, image_tiles(arr), arr["state"], instruction, stats
                )

            normal = infer(arr, row["instruction"])
            duplicate = infer(arr, row["instruction"])
            changed = dict(arr)
            for camera in CAMERAS:
                changed["images.goal_" + camera] = arr["images." + camera]
            null = np.tile([0.0] * 6 + [arr["state"][-1]], (16, 1))
            results.append(
                {
                    "seed": row["seed"],
                    "family": row["family"],
                    "repeat_max_abs": float(np.max(np.abs(normal - duplicate))),
                    "goal_replaced_by_current_max_abs": np.abs(
                        normal - infer(changed, row["instruction"])
                    )
                    .max(0)
                    .tolist(),
                    "mae": np.abs(normal - arr["action"]).mean(0).tolist(),
                    "stationary_mae": np.abs(null - arr["action"]).mean(0).tolist(),
                }
            )
    if len(results) != 6 or any(r["repeat_max_abs"] for r in results):
        raise ValueError("validation count or deterministic repeat differs")
    out.write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for k in ("assets", "export", "panel", "out"):
        parser.add_argument(k, type=Path)
    run(**vars(parser.parse_args()))
