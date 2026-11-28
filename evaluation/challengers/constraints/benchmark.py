"""Paired development diagnostics. The controller receives only TransferWorld.observe()."""

import argparse
import hashlib
import json
import time
from dataclasses import asdict
from pathlib import Path

import cv2
import numpy as np

from data_pipeline.sim.engine import provenance
from data_pipeline.transfer_world import world as native
from evaluation.challengers.vision_ik import kinematics

from .controller import ConstraintController
from .scenes import make_world, suite

HORIZON = 360


def final_predicates(w, goal):
    body = w.data.body(goal["object"])
    support = w.model.body(goal["support"]).id
    counterparts = contacts(w, body.id)
    err = body.xpos - goal["target"]
    return {
        "object": goal["object"],
        "support": goal["support"],
        "xy_error_m": float(np.linalg.norm(err[:2])),
        "z_error_m": float(abs(err[2])),
        "xy_tolerance_m": goal["tolerance"],
        "support_contact": bool(support in counterparts),
        "released": not any(w.model.body_rootid[b] == w._robot_root for b in counterparts),
        "angular_speed": float(np.linalg.norm(body.cvel[:3])),
        "speed_mps": float(np.linalg.norm(body.cvel[3:])),
        "upright_cos": float(body.xmat[8]),
        "upright_required": goal["upright"],
    }


def contacts(w, bid):
    result = set()
    for c in w.data.contact:
        if c.dist <= 0.0005:
            a, b = [int(w.model.geom_bodyid[g]) for g in c.geom]
            if a == bid:
                result.add(b)
            if b == bid:
                result.add(a)
    return result


def run(case, mode, engine_dir):
    with make_world(case, engine_dir) as w:
        w.reset()
        # Everything below that touches the world directly is evaluator telemetry.
        scene = w.teacher_scene()
        body = w.data.body("item0")
        start = body.xpos.copy()
        goal = next(g for g in scene["goals"] if g["object"] == "item0")
        initial = w.observe()
        fingerprint = hashlib.sha256(
            b"".join(
                initial[k][v].tobytes()
                for k in ("images", "goal")
                for v in ("wrist", "left", "right")
            )
        ).hexdigest()
        controller = ConstraintController()
        phases, max_lift, max_held_lift, pad_steps, max_xy = [], 0.0, 0.0, 0, 0.0
        pad_bodies = {
            int(w.model.geom_bodyid[g])
            for g in range(w.model.ngeom)
            if "pad" in (w.model.geom(g).name or "")
            and w.model.body(w.model.geom_bodyid[g]).name.startswith("gripper/")
        }
        outcomes = w.score()
        calls = []
        while w.steps < HORIZON and not outcomes["done"]:
            if mode == "constraints":
                obs = initial if w.steps == 0 else w.observe()
                t = time.perf_counter()
                rows = controller.act(obs)
                calls.append(time.perf_counter() - t)
                if not phases or phases[-1][1] != controller.stage:
                    phases.append([w.steps, controller.stage])
            else:
                rows = [[0.0] * 6 + [1.0]] * controller.period
            for row in rows:
                outcomes = w.step(row)
                lift = float(body.xpos[2] - start[2])
                max_lift = max(max_lift, lift)
                max_xy = max(max_xy, float(np.linalg.norm(body.xpos[:2] - start[:2])))
                if contacts(w, body.id) & pad_bodies:
                    pad_steps += 1
                    max_held_lift = max(max_held_lift, lift)
                if outcomes["done"] or w.steps == HORIZON:
                    break
        return {
            "case": asdict(case),
            "cohort": (
                "post_freeze" if case.seed in {60003, 60103, 851204} else "development_iteration"
            ),
            "mode": mode,
            "observation_sha256": fingerprint,
            "score": outcomes,
            "source_xyz_m": start.tolist(),
            "final_xyz_m": body.xpos.tolist(),
            "goal_xyz_m": goal["target"],
            "max_lift_m": max_lift,
            "max_lift_with_pad_contact_m": max_held_lift,
            "pad_contact_samples": pad_steps,
            "max_xy_displacement_m": max_xy,
            "final": [final_predicates(w, g) for g in scene["goals"]],
            "phases": phases,
            "inference_seconds": sum(calls),
            "inference_calls": len(calls),
        }, provenance(w.eng)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--engine-dir", type=Path)
    p.add_argument("--seeds", nargs="+", type=int)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    selected = [c for c in suite() if args.seeds is None or c.seed in args.seeds]
    if not selected or (args.seeds and set(args.seeds) != {c.seed for c in selected}):
        p.error("unknown seed")
    rows = []
    start = time.perf_counter()
    for c in selected:
        for mode in ("noop", "constraints"):
            row, runtime = run(c, mode, args.engine_dir)
            rows.append(row)
            print(
                c.case_id,
                mode,
                row["score"],
                "lift",
                round(row["max_lift_with_pad_contact_m"], 3),
                flush=True,
            )
        assert rows[-1]["observation_sha256"] == rows[-2]["observation_sha256"]
    files = [
        *Path(__file__).parent.glob("*.py"),
        Path(kinematics.__file__),
        Path(provenance.__code__.co_filename).resolve(),
        *Path(native.__file__).parent.glob("*.py"),
    ]
    root = Path(__file__).resolve().parents[3]
    result = {
        "horizon": HORIZON,
        "transfer_world_revision": "15104cb0ec82910c26eb61e9952ca5dcf8f18998",
        "runtime": runtime,
        "opencv": cv2.__version__,
        "elapsed_seconds": time.perf_counter() - start,
        "source_sha256": {
            str(f.relative_to(root)): hashlib.sha256(f.read_bytes()).hexdigest()
            for f in sorted(files)
        },
        "rows": rows,
    }
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
