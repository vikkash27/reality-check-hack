"""Development-only: fit the estimator's constants from captured runs and simulator truth.

    python calibrate.py /private/tmp/held_bolt_s10000 ... [--exclude 10000]

Prints the row biases (modelled silhouette row minus measured row) and the clamp pivot (the
least-squares point nearest every post-turn shank axis in the palm x-z plane). Truth is only
used offline here; the constants are then written into held_bolt.py by hand.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import held_bolt as hb  # noqa: E402

POST_TURN = ("standoff", "insert", "settle")


def frames(run: Path):
    meta = json.loads((run / "frames.json").read_text())
    for fr in meta["frames"]:
        if fr["phase"] in POST_TURN:
            yield meta["seed"], fr, (run / f"{fr['step']:04d}_wrist.jpg").read_bytes()


def measure(run_dirs, exclude=()):
    end_bias, head_bias, lines = [], [], []
    saved = hb.END_ROW_BIAS, hb.HEAD_ROW_BIAS
    hb.END_ROW_BIAS = hb.HEAD_ROW_BIAS = 0.
    try:
        for run in run_dirs:
            for seed, fr, jpeg in frames(run):
                if seed in exclude:
                    continue
                t, a = np.array(fr["truth"]["tip_in_palm"]), np.array(fr["truth"]["axis_in_palm"])
                lines.append((t, a))
                img = hb.decode(jpeg)
                line = hb._centre_line(img.astype(np.float32), t, a)
                if line is None:
                    continue
                coef, _, inside = line
                end = hb._shank_end(img, coef, inside)
                if end is not None:
                    end_bias.append(hb.lowest_row(t, -a, hb.END_RADIUS) - end[0])
                    head = hb._head_top_row(img, coef, end[0])
                    if head is not None:
                        head_bias.append(hb.head_top_row(t, a) - head[0])
    finally:
        hb.END_ROW_BIAS, hb.HEAD_ROW_BIAS = saved
    A, b = [], []
    for t, a in lines:
        n = np.array([-a[2], a[0]]) / np.hypot(a[0], a[2])
        A.append(n)
        b.append(n @ t[[0, 2]])
    pivot = np.linalg.lstsq(np.array(A), np.array(b), rcond=None)[0]
    resid = np.array(A) @ pivot - b
    return {"end_row_bias": float(np.median(end_bias)), "end_row_bias_iqr": np.percentile(end_bias, [25, 75]).tolist(),
            "head_row_bias": float(np.median(head_bias)), "head_row_bias_iqr": np.percentile(head_bias, [25, 75]).tolist(),
            "n_end": len(end_bias), "n_head": len(head_bias), "pivot_xz_m": pivot.tolist(),
            "pivot_residual_mm_max": float(np.abs(resid).max() * 1e3),
            "tip_in_palm_median": np.median([t for t, _ in lines], 0).tolist()}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("runs", nargs="+", type=Path)
    parser.add_argument("--exclude", type=int, nargs="*", default=[])
    args = parser.parse_args()
    print(json.dumps(measure(args.runs, set(args.exclude)), indent=1))
