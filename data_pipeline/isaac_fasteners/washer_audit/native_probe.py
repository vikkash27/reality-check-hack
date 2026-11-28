"""Measure stock washer CAD, native collider clearance and passive seating under the frozen practice pack."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from data_pipeline.sim import engine
from evaluation.challengers.nut_pose_scale.bench import digest

PACK = "60b22acaa2deda6b93b18d8af04e178f62a7c561"
ENGINE = "ca154939daf7f9841adffde639f1cafae994fe7a9436fc07d19b83db13d8202b"
SEED = 13844701


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def part_spec(name, part, spawn_xy, pose="lying"):
    return {
        "id": name,
        "part": part,
        "spawn": {"xy": spawn_xy, "pose": pose, "jitter": [0, 0], "yaw_jitter_deg": 0},
    }


def task(tt, goals, bolt=None):
    parts = [part_spec("ring", "washer_m33", [0.73, -0.23])]
    if bolt:
        parts.append(part_spec("pin", bolt, [0.53, -0.30], "standing"))
    return tt.TableTask.from_pack(
        {
            "task_id": "washer_audit",
            "kind": "tabletop",
            "visibility": "public",
            "instructions": ["Check the washer fit."],
            "parts": parts,
            "goals": goals,
        }
    )


def prepare(eng, descriptor, seed=SEED):
    env = eng.TabletopEnv(descriptor)
    env.configure_episode("three_view", 1200, None)
    env.render = False
    env.reset(seed, options={"profile": "public", "room": "workshop"})
    if not env.enforce_safety_stop:
        raise RuntimeError("Protective stops must be enabled")
    return env


def measure_cad(part):
    with part.mesh_path.open() as f:
        vertices = np.array(
            [
                [float(x) for x in line.split()[1:4]]
                for line in f
                if line.startswith("v ")
            ]
        )
    radius = np.linalg.norm(vertices[:, :2], axis=1)
    return {
        "kit_id": part.part_id,
        "mesh": part.mesh_path.name,
        "mesh_sha256": sha(part.mesh_path),
        "standard": part.standard,
        "nominal_od_bore_thickness_mm": (
            1000 * np.array([part.outer_diameter, part.hole, part.thickness])
        ).tolist(),
        "mesh_vertex_od_bore_thickness_mm": [
            2000 * float(radius.max()),
            2000 * float(radius.min()),
            1000 * float(np.ptp(vertices[:, 2])),
        ],
        "xyz_span_mm": (1000 * np.ptp(vertices, axis=0)).tolist(),
        "vertex_count": len(vertices),
    }


def ring_boxes(env, role):
    m = env.model
    ids = [
        i
        for i in range(m.ngeom)
        if m.geom_bodyid[i] == env.part_body[role] and m.geom_contype[i]
    ]
    return [
        {
            "name": m.geom(i).name,
            "position_m": m.geom_pos[i].tolist(),
            "quaternion_wxyz": m.geom_quat[i].tolist(),
            "half_size_m": m.geom_size[i].tolist(),
            "type": int(m.geom_type[i]),
            "friction": m.geom_friction[i].tolist(),
        }
        for i in ids
    ]


def axial_probe(mj, boxes, diameter_mm, offset_mm):
    """Gravitational drop on one z slide. Lateral displacement and tilt are locked."""
    spec = mj.MjSpec()
    spec.option.timestep = 0.0005
    for b in boxes:
        if b["type"] != int(mj.mjtGeom.mjGEOM_BOX):
            raise ValueError("Compiled contact ring changed")
        spec.worldbody.add_geom(
            type=mj.mjtGeom.mjGEOM_BOX,
            name=b["name"],
            pos=b["position_m"],
            quat=b["quaternion_wxyz"],
            size=b["half_size_m"],
            friction=b["friction"],
        )
    pin = spec.worldbody.add_body(name="probe", pos=[offset_mm / 1000, 0, 0.02])
    pin.add_joint(type=mj.mjtJoint.mjJNT_SLIDE, axis=[0, 0, 1])
    pin.add_geom(
        type=mj.mjtGeom.mjGEOM_CYLINDER, size=[diameter_mm / 2000, 0.006, 0], mass=0.025
    )
    m = spec.compile()
    d = mj.MjData(m)
    first = None
    min_z = 0.02
    for _ in range(360):
        mj.mj_step(m, d)
        z = float(d.xpos[1, 2])
        min_z = min(min_z, z)
        if d.ncon and first is None:
            first = float(d.time)
    # The top of the 12 mm pin must pass the underside of the 5 mm washer.
    return {
        "diameter_mm": diameter_mm,
        "offset_x_mm": offset_mm,
        "pin_length_mm": 12,
        "duration_s": float(d.time),
        "first_contact_s": first,
        "min_center_z_mm": 1000 * min_z,
        "cleared_entire_thickness": min_z + 0.006 < -0.0025,
    }


def rest_state(env, name):
    pos, rot = env.part_pose(name)
    return {
        "xyz_mm": (1000 * pos).tolist(),
        "axis_z": rot[:, 2].tolist(),
        "mass_g": 1000 * env.mass(name),
    }


def contacts(env, name):
    m, d = env.model, env.data
    result = set()
    for c in d.contact[: d.ncon]:
        a, b = int(c.geom1), int(c.geom2)
        for i, j in ((a, b), (b, a)):
            if m.geom_bodyid[i] == env.part_body[name]:
                result.add(m.geom(j).name)
    return sorted(result)


def passive(eng, tt, seat=None, bolt=None, stack_in_hole=False):
    goals = (
        [{"part": "ring", "seat": seat}] if seat else [{"part": "ring", "on": "pin"}]
    )
    if stack_in_hole:
        goals.append({"part": "pin", "seat": seat, "on": "ring"})
    try:
        typed = task(tt, goals, bolt)
    except ValueError as exc:
        return {
            "bolt": bolt,
            "goals": goals,
            "parser_accepts": False,
            "reason": str(exc),
        }
    env = prepare(eng, typed)
    try:
        reset = env.state_hash()
        start = rest_state(env, "ring")
        for goal in env.task.goals:
            xyz, quat = env.seated_pose(goal)
            start_z = xyz[2]
            if seat is None:
                # Release the washer above the tip so it has to traverse the full actual upright shank.
                xyz[2] = env.bolt_points("pin")["tip"][2] + 0.0025 + 0.008
            else:
                xyz[2] += 0.010 if goal.part == "ring" else 0.015
            env._set_part(env.data, goal.part, xyz, quat)
            eng.mujoco.mj_forward(env.model, env.data)
            if goal.part == "ring":
                height_mm = 1000 * (xyz[2] - start_z)
        before = rest_state(env, "ring")
        hold = eng.schema.JointDelta(values=[0.0] * 6, gripper=1.0)
        for _ in range(100):
            outcome = env.step(hold)
            if outcome.done:
                break
        return {
            "goals": goals,
            "bolt": bolt,
            "parser_accepts": True,
            "reset_hash": reset,
            "native_reset_ring": start,
            "release_centroid": before,
            "ring_drop_height_above_seated_mm": height_mm,
            "final": rest_state(env, "ring"),
            "ring_contacts": contacts(env, "ring"),
            "goal_released": [bool(g.released) for g in env.last_eval.goals],
            "goal_pose_ok": [bool(g.pose_ok) for g in env.last_eval.goals],
            "goal_at_rest": [bool(g.at_rest) for g in env.last_eval.goals],
            "steps": env.step_count,
            "required_hold": tt.HOLD_STEPS,
            "held_steps": env.hold,
            "scored_hold": bool(outcome.success),
            "practice_score": float(outcome.score),
            "protective_stop": env.protective_stop,
        }
    finally:
        env.close()


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--engine", type=Path, required=True)
    cli.add_argument("--out", type=Path, required=True)
    args = cli.parse_args()
    eng = engine.load(args.engine)
    from rc_engine.tasks import tabletop as tt

    provenance = engine.provenance(eng)
    if provenance["bundle_published_from"] != PACK or digest(eng.dir) != ENGINE:
        raise ValueError("Unexpected organiser pack or engine content")
    public = []
    for seed in (SEED, SEED + 2, SEED + 4):
        env = prepare(eng, "bolt_to_tray", seed)
        try:
            ring = next(p for p in env.task.parts if p.part.part_id == "washer_m33")
            public.append(
                {
                    "seed": seed,
                    "reset_hash": env.state_hash(),
                    "target": ring.part.part_id,
                    "pose": rest_state(env, ring.name),
                    "contacts": contacts(env, ring.name),
                    "goal_seat": env.task.goals[0].seat,
                }
            )
            boxes = ring_boxes(env, ring.name)
        finally:
            env.close()
    seat_dict = tt.seats_for(tt.FIXTURE_SPEC, tt.NOMINAL_POSE)
    bolts = [p for p in tt.KIT.values() if p.shape == "bolt"]
    axial = [
        axial_probe(eng.mujoco, boxes, float(round(b.diameter * 1000, 3)), 0)
        for b in bolts
    ]
    axial.extend(
        axial_probe(eng.mujoco, boxes, d, o)
        for d, o in ((33.0, 0.0), (35.0, 0.0), (36.0, 0.0), (30.0, 2.5))
    )
    tests = [passive(eng, tt, seat=k) for k in seat_dict]
    tests.extend(passive(eng, tt, bolt=b.part_id) for b in bolts)
    tests.extend(
        passive(
            eng,
            tt,
            seat="bore_m" + str(round(b.diameter * 1000)),
            bolt=b.part_id,
            stack_in_hole=True,
        )
        for b in bolts
    )
    asset_dir = eng.dir / "rc_engine/assets"
    result = {
        "task": "WAS-99",
        "base_commit": "ad4bc7f720c2ff439be5422057dfddc02774d215",
        "purpose": "Privileged passive fit diagnostics. Zero policy attempts and zero training labels.",
        "provenance": {k: v for k, v in provenance.items() if k != "engine_dir"},
        "engine_tree_sha256": ENGINE,
        "source_files": {
            str(p.relative_to(eng.dir)): sha(p)
            for p in [
                asset_dir / "fasteners/manifest.json",
                asset_dir / "fixture/fixture_v3.json",
                asset_dir / "tasks/bolt_to_tray.json",
                eng.dir / "rc_engine/tasks/tabletop.py",
            ]
        },
        "stock_target": measure_cad(tt.KIT["washer_m33"]),
        "clutter_cad": [
            measure_cad(p)
            for p in tt.KIT.values()
            if p.shape == "washer" and p.part_id != "washer_m33"
        ],
        "public_reset_test": public,
        "native_allowed_washer_spawn_poses": tt.START_POSES["washer"],
        "active_stock_contact_boxes": boxes,
        "native_ring_density_kg_m3": tt.PART_DENSITY,
        "axial_method": "Copied all 16 measured stock body-frame contact boxes into an isolated fixed-ring model. One gravity-driven cylinder on a z-only slide falls for 180ms; no lateral escape or tilt.",
        "axial_pin_trials": axial,
        "stock_bolts": [
            {
                "id": b.part_id,
                "shank_mm": 1000 * b.diameter,
                "across_flats_mm": 1000 * b.across_flats,
                "length_under_head_mm": 1000 * b.length,
            }
            for b in bolts
        ],
        "bores": [
            {
                "id": k,
                "diameter_mm": s.diameter * 1000,
                "mouth_diameter_mm": (s.diameter + 2 * s.chamfer) * 1000,
            }
            for k, s in seat_dict.items()
            if s.kind == "hole_vertical"
        ],
        "native_passive_score_tests": tests,
        "interpretation": "A centred shank may pass through a washer whose bore cannot rest on that bolt head. A fixture-over-hole goal supports the washer on the top face. The public odd-seed goal uses tray containment and release. Scores here arise from hand-set starts and subsequent unforced settling.",
    }
    with args.out.open("x") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
