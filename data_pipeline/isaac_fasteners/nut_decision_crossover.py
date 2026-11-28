"""Diagnose exterior-shape effects with all three M24 geometries on the same layouts."""

import argparse
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from functools import partial
from pathlib import Path

import cv2
import numpy as np

from data_pipeline.isaac_fasteners.nut_decision import read, task
from data_pipeline.nut_teacher.common import (
    PACK,
    TEACHER,
    check_participant,
    dump,
    external,
    sha,
)
from data_pipeline.sim import engine
from evaluation.challengers.fastener_goals.benchmark import episode
from evaluation.challengers.nut_pose_scale.bench import Instrument

GEOMETRY = ("nut_m24", "nut_shallow_chamfer", "nut_deep_chamfer")


def crossover(case, *, root):
    cv2.setNumThreads(1)
    os.environ["RC_SAFETY_STOP"] = "enforce"
    extern = root / "extern"
    sys.path.insert(0, str((extern / "participant").resolve()))
    import kit_choice
    from transfer_dispatch.policy import TransferDispatchPolicy

    eng = engine.load()
    if engine.provenance(eng)["bundle_published_from"] != PACK:
        raise ValueError("Wrong native pack")
    original = kit_choice.nut_placement
    external(extern, "readout").install("rgb")
    rows = []
    try:
        for geometry in GEOMETRY:
            version = deepcopy(case)
            version["specs"]["24"]["parts"][0]["part"] = geometry
            if geometry == "nut_m24":
                version.pop("m24_asset")
            else:
                version["m24_asset"] = geometry
            env = eng.TabletopEnv(task(version, 24))
            try:
                meter = Instrument(env)
                env.step = meter.step
                start = {}
                reset = env.reset

                def capture_reset(*args, env=env, reset=reset, start=start, **kwargs):
                    obs = reset(*args, **kwargs)
                    for name in env.part_body:
                        xyz, rot = env.part_pose(name)
                        start[name] = {
                            "xyz": xyz.tolist(),
                            "yaw_deg": float(
                                np.degrees(np.arctan2(rot[1, 0], rot[0, 0]))
                            ),
                        }
                    return obs

                env.reset = capture_reset
                policy = TransferDispatchPolicy()
                policy.load()
                row = episode(eng, env, policy, case["room"], case["seed"], "anonymous")
                if geometry == case["m24_asset"]:
                    journal = read(
                        root / "episodes" / str(case["seed"]) / "24/episode.json"
                    )
                    if (
                        row["initial_state"] != journal["initial"]["physics"]
                        or row["score"] != journal["score"]
                    ):
                        raise ValueError("Crossover reference failed to reproduce")
                rows.append(
                    {
                        "seed": case["seed"],
                        "room": case["room"],
                        "part": geometry,
                        "reset": row["initial_state"],
                        "images": row["initial_images"],
                        "source_start": start,
                        "source_selected": row["selected"],
                        "score": row["score"],
                        "success": row["success"],
                        "applied_sha256": row["applied_sha256"],
                        "steps": row["steps"],
                        "stop": env.protective_stop,
                        "decoys_clear": env.last_eval.decoys_clear,
                        "released": env.last_eval.goals[0].released,
                        "hold": env.hold,
                        "clamps": dict(meter.clamps),
                        "bilateral_samples": meter.pinch_steps["m24"],
                        "max_bilateral_lift_mm": meter.lift_mm.get("m24", 0.0),
                        "reason": row["reason"],
                    }
                )
                print(case["seed"], geometry, row["success"], row["score"], flush=True)
            finally:
                env.close()
    finally:
        kit_choice.nut_placement = original
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    root = args.root.resolve()
    check_participant(root / "extern/participant")
    out = root / "teacher_crossover.json"
    if out.exists():
        raise FileExistsError(out)
    with ProcessPoolExecutor(args.workers) as pool:
        rows = [
            row
            for group in pool.map(
                partial(crossover, root=root), read(root / "panel.json")["cases"]
            )
            for row in group
        ]
    dump(
        out,
        {
            "panel_sha256": sha(root / "panel.json"),
            "pack": PACK,
            "teacher": TEACHER,
            "geometry": GEOMETRY,
            "design": "M24 request only, same eight training seeds, room and spawn draws",
            "accepted_action_windows": 0,
            "rows": rows,
        },
    )


if __name__ == "__main__":
    main()
