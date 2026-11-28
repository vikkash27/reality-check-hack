"""Check mixed-part pocket feasibility with native drops before collecting teacher actions."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from data_pipeline.projectsim_curriculum.panel import task_for
from data_pipeline.sim import engine
from evaluation.challengers.nut_pose_scale.bench import digest

PACK = "60b22acaa2deda6b93b18d8af04e178f62a7c561"
SEED = 8838000
ROOM = "workshop"
RELEASES = ((0., 0.), (5., 0.), (15., 0.), (0., 2.))


def scenario(tt, part, size):
    return tt.TableTask.from_json(dict(
        task_id="projectsim_mixed_hex_fit", kind="tabletop", visibility="public",
        instructions=[f"Seat the M{size} nut in its matching hex pocket."],
        parts=[
            dict(id="target", part=part.part_id, spawn=dict(xy=[.74, -.25], pose="lying", yaw_deg=22)),
            dict(id="other_nut", part="nut_m36" if size == 24 else "nut_m24",
                 spawn=dict(xy=[.60, -.34], pose="on_edge", yaw_deg=65)),
            dict(id="ring", part="washer_m33", spawn=dict(xy=[.51, -.18], pose="lying")),
        ],
        goals=[dict(part="target", seat=f"hex_m{size}")],
        decoys=[dict(part=label, not_in=list(tt.seats_for(tt.FIXTURE_SPEC, tt.NOMINAL_POSE)))
                for label in ("other_nut", "ring")],
    ), default_visibility="public", kit={**tt.KIT, part.part_id: part})


def drop(eng, tt, env, yaw_deg, offset_mm):
    env.configure_episode("three_view", 1200, None)
    env.render = False
    env.reset(SEED, options={"profile": "public", "room": ROOM})
    goal = env.task.goals[0]
    seat = env.seats[goal.seat]
    part = env.task.part(goal.part).part
    start = {name: dict(xyz_m=env.part_pose(name)[0].tolist(), axis_z=env.part_pose(name)[1][:, 2].tolist())
             for name in env.part_body}
    reset_hash = env.state_hash()
    start_xyz, orientation = env.seated_pose(goal)
    start_xyz += [offset_mm / 1000, 0., .015]
    orientation = tt._quat_mul(tt._yaw_quat(np.deg2rad(yaw_deg)), orientation)
    env._set_part(env.data, goal.part, start_xyz, orientation)
    eng.mujoco.mj_forward(env.model, env.data)
    hold = eng.schema.JointDelta(values=[0.] * 6, gripper=1.)
    for _ in range(80):
        latest = env.step(hold)
        if latest.done:
            break
    state = env.last_eval.goals[0]
    collider = env.model.geom("part_target_hit_0")
    return dict(part=part.part_id, goal=goal.seat, reset_hash=reset_hash, start=start,
                part_across_flats_mm=1000 * part.across_flats,
                seat_across_flats_mm=1000 * seat.across_flats,
                mass_g=1000 * env.mass(goal.part), collider_active=bool(collider.contype[0]),
                collider_class=eng.mujoco.mjtGeom(int(collider.type[0])).name,
                offset_world_x_mm=offset_mm, yaw_offset_deg=yaw_deg, release_height_above_seated_mm=15,
                final_distance_mm=1000 * state.distance, final_xyz_m=env.part_pose(goal.part)[0].tolist(),
                settled=bool(state.at_rest), pose_ok=bool(state.pose_ok), released=bool(state.released),
                met_scored_hold=bool(latest.success), decoys_clear=bool(env.last_eval.decoys_clear),
                steps=env.step_count, stop=env.protective_stop, action_training_eligible=False)


def run(engine_path, assets):
    eng = engine.load(engine_path)
    runtime = engine.provenance(eng)
    if runtime["bundle_published_from"] != PACK:
        raise ValueError("The measured fit panel needs the current organiser pack")
    runtime.pop("engine_dir")
    from rc_engine.tasks import tabletop as tt
    manifest = assets / "assets.json"
    parts = [(tt.KIT["nut_m24"], 24), (tt.KIT["nut_m36"], 36)]
    for entry in json.loads(manifest.read_text())["assets"]:
        if entry["kind"] == "nut":
            parts.append((task_for(tt, entry, assets).part("nut").part, 24))
    rows = []
    for part, size in parts:
        env = eng.TabletopEnv(scenario(tt, part, size))
        try:
            for yaw, offset in RELEASES:
                rows.append(drop(eng, tt, env, yaw, offset))
        finally:
            env.close()
    return dict(kind="passive_seat_fit", seed=SEED, room=ROOM, runtime=runtime,
                engine_tree_sha256=digest(eng.dir), assets_sha256=sha256(manifest.read_bytes()).hexdigest(),
                policy_demonstrations=0, rows=rows)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--engine", type=Path, required=True)
    cli.add_argument("--assets", type=Path, required=True)
    cli.add_argument("--out", type=Path, required=True)
    args = cli.parse_args()
    result = run(args.engine, args.assets)
    with args.out.open("x") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write("\n")
