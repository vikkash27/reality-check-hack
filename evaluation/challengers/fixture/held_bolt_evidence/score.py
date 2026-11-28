"""Development-only scoring of held_bolt.estimate against simulator truth recorded by capture.py.

    python score.py RUN [RUN ...] [--loo] [--json OUT] [-v]

Scores every post-turn frame (standoff, insert, settle). `lateral_xy_mm` is the base-frame XY
distance between the fitted and true tip with the measured palm pose, i.e. the error a
controller would make placing the tip over a bore. `--loo` refits the calibrated constants
(row biases and clamp pivot) without the scored seed first. Truth is read only to score.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import calibrate  # noqa: E402
import held_bolt as hb  # noqa: E402

POST_TURN = ("standoff", "insert", "settle")


def score(run: Path) -> dict:
    meta = json.loads((run / "frames.json").read_text())
    rows, tracker = [], hb.HeldBoltTracker()
    for fr in meta["frames"]:
        if fr["phase"] not in POST_TURN:
            continue
        jpeg = (run / f"{fr['step']:04d}_wrist.jpg").read_bytes()
        fit = hb.estimate(jpeg)
        fused = tracker.update({"images": {"wrist": jpeg}})
        truth = np.array(fr["truth"]["tip_in_palm"])
        rot = hb.palm_rotation(fr["proprio"])

        def lateral(tip):
            return float(np.linalg.norm((rot @ (tip - truth))[:2]) * 1e3)

        rows.append({"step": fr["step"], "phase": fr["phase"], "ok": fit.ok, "method": fit.method,
                     "reason": fit.reason, "truth_mm": (truth * 1e3).round(2).tolist(),
                     "fit_mm": (fit.tip_in_palm * 1e3).round(2).tolist(), "lateral_xy_mm": lateral(fit.tip_in_palm),
                     "fused_lateral_xy_mm": lateral(fused.tip_in_palm),
                     "prior_lateral_xy_mm": lateral(hb.PRIOR_TIP_IN_PALM),
                     "diag": {k: v for k, v in fit.diagnostics.items() if k != "tip_uv"}})
    ok = [r for r in rows if r["ok"]]

    def stats(key, subset):
        x = np.array([r[key] for r in subset])
        return None if not len(x) else {"median": round(float(np.median(x)), 3), "p90": round(float(np.percentile(x, 90)), 3),
                                        "max": round(float(x.max()), 3)}

    return {"seed": meta["seed"], "frames": len(rows), "ok": len(ok),
            "methods": {m: sum(r["method"] == m for r in rows) for m in {r["method"] for r in rows}},
            "lateral_xy_mm": stats("lateral_xy_mm", ok), "fused_lateral_xy_mm": stats("fused_lateral_xy_mm", rows),
            "prior_lateral_xy_mm": stats("prior_lateral_xy_mm", rows),
            "within_2p5mm": round(sum(r["lateral_xy_mm"] <= 2.5 for r in ok) / max(len(rows), 1), 3), "rows": rows}


def apply(constants: dict) -> None:
    hb.END_ROW_BIAS = constants["end_row_bias"]
    hb.HEAD_ROW_BIAS = constants["head_row_bias"]
    hb.PIVOT_IN_PALM = np.array([constants["pivot_xz_m"][0], hb.PIVOT_IN_PALM[1], constants["pivot_xz_m"][1]])


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", nargs="+", type=Path)
    parser.add_argument("--loo", action="store_true")
    parser.add_argument("--json", type=Path)
    parser.add_argument("-v", "--verbose", action="store_true")
    args = parser.parse_args()
    shipped = {"end_row_bias": hb.END_ROW_BIAS, "head_row_bias": hb.HEAD_ROW_BIAS,
               "pivot_xz_m": [hb.PIVOT_IN_PALM[0], hb.PIVOT_IN_PALM[2]]}
    results = []
    for run in args.runs:
        seed = json.loads((run / "frames.json").read_text())["seed"]
        constants = calibrate.measure(args.runs, {seed}) if args.loo else shipped
        apply(constants)
        result = score(run)
        result["constants"] = {k: constants[k] for k in ("end_row_bias", "head_row_bias", "pivot_xz_m")}
        results.append(result)
        apply(shipped)
        if args.verbose:
            for r in result["rows"]:
                print(r["step"], r["phase"], r["method"], r["truth_mm"], r["fit_mm"], round(r["lateral_xy_mm"], 2))
        print(json.dumps({k: v for k, v in result.items() if k != "rows"}))
    every = [r for res in results for r in res["rows"]]
    lat = np.array([r["lateral_xy_mm"] for r in every if r["ok"]])
    summary = {"mode": "leave_one_seed_out" if args.loo else "shipped_constants", "frames": len(every),
               "ok": int(len(lat)), "lateral_xy_mm_median": float(np.median(lat)),
               "lateral_xy_mm_p90": float(np.percentile(lat, 90)), "lateral_xy_mm_max": float(lat.max()),
               "within_2p5mm": float(np.mean(lat <= 2.5)) * len(lat) / len(every),
               "fused_max_mm": max(res["fused_lateral_xy_mm"]["max"] for res in results)}
    print(json.dumps(summary))
    if args.json:
        args.json.write_text(json.dumps({"summary": summary, "seeds": [{k: v for k, v in r.items() if k != "rows"}
                                                                       for r in results]}, indent=1) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
