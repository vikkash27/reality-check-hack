"""Development-only physical teacher for the M16 subgoal of bolt_and_nut_to_fixture.

World coordinates use the table surface as z=0. Simulator part +X points from
tip to head. Only applied joint increments and absolute gripper targets drive
the live simulator. The shared inverse kinematics solver uses a scratch MjData.
Run with the pinned engine interpreter and --seed SEED --verify --out NEW_DIR.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np

from . import engine
from .replay import replay_fast, wire_action
from .seeds import check_seed
from .teacher import BoltToTrayTeacher, Phase, UnsupportedScene, frame_from_x

TASK = "bolt_and_nut_to_fixture"
UP = np.array([0.0, 0.0, 1.0])


def unit(v):
    return v / np.linalg.norm(v)


def basis(axis, heading):
    """Orthonormal basis with its x axis fixed and its z axis closest to heading."""
    y = unit(np.cross(heading, axis))
    return np.column_stack((axis, y, np.cross(axis, y)))


class FixtureBoltTeacher(BoltToTrayTeacher):
    def __init__(self, env, mj, grasp_fraction=0.32, release_height=0.032):
        self.fraction = grasp_fraction  # bearing face -> shank tip
        self.release_height = release_height  # signed tip height above the top face
        super().__init__(env, mj)

    def _plan(self):
        pts = self.env.bolt_points(self.part.name)
        if self.part.part.part_id != "bolt_m16x50" or abs(pts["axis"][2]) > 0.25:
            raise UnsupportedScene("expected a lying M16x50 bolt")
        self.goal = next(g for g in self.env.task.goals if g.part == self.part.name)
        self.seat = self.env.seats[self.goal.seat]
        grasp = pts["under_head"] + self.fraction * (pts["tip"] - pts["under_head"])
        tangent = pts["axis"][:2]
        if tangent @ self.site_pose(self.q_target)[1][:2, 0] < 0:
            tangent = -tangent
        rotation = frame_from_x(tangent)
        palm = np.array([*grasp[:2], self.reach + 0.002])
        self.plan_info = {
            "initial_axis_headward_world": pts["axis"].tolist(),
            "grasp_world": grasp.tolist(),
            "grasp_fraction": self.fraction,
            "palm_world": palm.tolist(),
            "palm_rotation": rotation.tolist(),
            "release_height_m": self.release_height,
            "seat_xy": list(self.seat.xy),
            "top_world_z": self.seat.top_z,
            "finger_reach": self.reach,
            "open_pad_centre_depth": self.pad_offset,
        }
        return [
            Phase("approach", 1, palm + 0.15 * UP, rotation, 0.011, 20),
            Phase("descend", 1, palm, rotation, 0.004, 24),
            Phase("close", 0, wait=24),
            Phase("lift", 0, palm + 0.27 * UP, rotation, 0.006, 20),
            Phase("orient", 0),
            Phase("standoff", 0),
            Phase("align_release", 0),
            Phase("settle", 0, wait=10),
            Phase("release", 1, wait=24),
            Phase("retreat", 1),
            Phase("hold", 1, wait=10**9),
        ]

    def _palm_pose(self):
        d, tip = self.env.data, self.env.tip
        return d.site_xpos[tip].copy(), d.site_xmat[tip].reshape(3, 3).copy()

    def _set_tip_goal(self, above):
        """Measure the grasp again at each waypoint to compensate for pad slip."""
        pts = self.env.bolt_points(self.part.name)
        palm, rot = self._palm_pose()
        axis_local = rot.T @ pts["axis"]
        tip_local = rot.T @ (pts["tip"] - palm)
        # Leave the wrist inward of the hole and free to withdraw towards the robot.
        heading = unit(np.array([*self.seat.xy, 0.0]))
        desired = basis(UP, heading) @ basis(axis_local, np.array([0.0, 0.0, 1.0])).T
        tip_goal = np.array([*self.seat.xy, self.seat.top_z + above])
        return tip_goal - desired @ tip_local, desired, tip_local, axis_local

    def _begin_phase(self, control_step):
        ph = self.phase
        heights = {
            "orient": 0.17,
            "standoff": 0.032,
            "align_release": self.release_height,
            "raised_align": 0.18,
            "raised_refine": 0.18,
        }
        if ph.name in heights:
            ph.pos, ph.rot, offset, axis = self._set_tip_goal(heights[ph.name])
            ph.speed = {
                "orient": 0.006,
                "standoff": 0.004,
                "align_release": 0.002,
                "raised_align": 0.003,
                "raised_refine": 0.003,
            }[ph.name]
            ph.wait = 24
            self.plan_info[ph.name] = {
                "tip_in_palm": offset.tolist(),
                "axis_in_palm": axis.tolist(),
                "palm_world": ph.pos.tolist(),
                "palm_rotation": ph.rot.tolist(),
            }
        if ph.name == "retreat":
            palm, ph.rot = self._palm_pose()
            ph.pos = palm + 0.065 * UP
            ph.speed, ph.wait = 0.005, 24
        super()._begin_phase(control_step)

    def _on_phase_end(self):
        if self.phase.name != "settle":
            return
        pts = self.env.bolt_points(self.part.name)
        lateral = float(np.linalg.norm(pts["tip"][:2] - self.seat.xy))
        head_up = float(pts["axis"][2])
        self.plan_info["release_check"] = {
            "lateral_error_m": lateral,
            "head_up_cosine": head_up,
        }
        mouth_radius = self.seat.diameter / 2 + self.seat.chamfer
        if lateral > mouth_radius or head_up < 0.995:
            # A horizontal wrist can bottom on the table. Reacquire the bore axis
            # at a higher standoff, then take a second measurement after settling.
            next_index = self.state.phase_index + 1
            self.phases[next_index:next_index] = [
                Phase("raised_align", 0),
                Phase("raised_refine", 0),
                Phase("raised_settle", 0, wait=12),
            ]


def contacts(env):
    bolt, robot_obstacles = set(), set()
    for contact in env.data.contact:
        geoms = [env.model.geom(g) for g in (contact.geom1, contact.geom2)]
        names = [g.name or env.model.body(int(g.bodyid[0])).name for g in geoms]
        if any("small_bolt_hit" in n for n in names):
            bolt.add(tuple(names))
        elif any(n.startswith("fixture_piece") or n == "table" for n in names):
            bodies = [env.model.body(int(g.bodyid[0])).name for g in geoms]
            if any("gripper/" in b or b.endswith("_link") for b in bodies):
                robot_obstacles.add(tuple(names))
    return {"bolt": sorted(bolt), "robot_table_or_fixture": sorted(robot_obstacles)}


def snapshot(env, teacher):
    pts = env.bolt_points(teacher.part.name)
    palm, rotation = teacher._palm_pose()
    return {
        "step": env.step_count,
        "points": {k: v.tolist() for k, v in pts.items()},
        "palm": palm.tolist(),
        "rotation": rotation.tolist(),
        "contacts": contacts(env),
        "target_rad": env.target.tolist(),
        "measured_rad": env.data.qpos[:6].tolist(),
        "goals": [asdict(s) for s in env.evaluate().goals],
        "measures": [asdict(m) for m in env.goal_measures(teacher.goal)],
    }


def rollout(eng, args):
    check_seed(args.seed)
    if args.out and args.out.exists():
        raise FileExistsError(args.out)
    started = time.perf_counter()
    env = eng.TabletopEnv(TASK)
    try:
        env.render = False
        env.configure_episode("three_view", 1200, None)
        env.reset(args.seed, {"profile": "public"})
        teacher = FixtureBoltTeacher(
            env, eng.mujoco, args.grasp_fraction, args.release_height
        )
        history, actions, applied, hashes = {}, [], [], []
        scaled = {"tcp_speed": 0, "elbow_speed": 0, "joint_clamp": 0}
        bolt_met_steps = 0
        force_peak = {"newton": 0.0}
        first_pinch = None
        for step in range(1200):
            delta, grip, phase = teacher.act(step)
            if phase not in history:
                history[phase] = snapshot(env, teacher)
            old = env.target.copy()
            row = [*delta, grip]
            (action,) = eng.schema.parse_action(wire_action(row))
            result = env.step(action)
            teacher.observe(env.target)
            force = env.safety_peaks["tcp_force_n"]
            if force > force_peak["newton"]:
                force_peak = {
                    "newton": force,
                    "step": env.step_count,
                    "phase": phase,
                    "end_step_contacts": contacts(env),
                }
            if first_pinch is None and phase in ("close", "lift"):
                pairs = contacts(env)["bolt"]
                if all(
                    any(f"gripper/{side}_pad1" in pair for pair in pairs)
                    for side in ("left", "right")
                ):
                    first_pinch = snapshot(env, teacher)
            actions.append(row)
            applied.append([*(env.target - old), grip])
            hashes.append(env.state_hash())
            for name in scaled:
                scaled[name] += result.limits["speed_scaled"][name]
            bolt_met_steps = bolt_met_steps + 1 if env.last_eval.goals[0].met else 0
            if result.done or (phase == "hold" and teacher.state.phase_step >= 40):
                break
        history["final"] = snapshot(env, teacher)
        final = asdict(env.last_eval)
        mesh = teacher.part.part.mesh_path
        record = {
            "task": TASK,
            "profile": "public",
            "seed": args.seed,
            "steps": env.step_count,
            "room": env.episode.room,
            "plan": teacher.plan_info,
            "phases": history,
            "official_score_at_stop": result.score,
            "official_success": result.success,
            "official_final_eval": final,
            "consecutive_bolt_met_at_stop": bolt_met_steps,
            "first_bilateral_bolt_pinch": first_pinch,
            "tcp_force_peak": force_peak,
            "clamps": scaled,
            "safety_peaks": env.safety_peaks,
            "peak_abs_applied_rad": float(np.max(np.abs(np.array(applied)[:, :6]))),
            "teacher_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "mesh_sha256": hashlib.sha256(mesh.read_bytes()).hexdigest(),
            "checkout_revision": subprocess.check_output(
                ["git", "rev-parse", "HEAD"], cwd=Path(__file__).parent, text=True
            ).strip(),
            "runtime": engine.provenance(eng),
            "native_rollout_seconds": time.perf_counter() - started,
        }
    finally:
        env.close()

    if args.verify:
        record["replay"] = replay_fast(
            eng, TASK, args.seed, "public", 1200, np.asarray(actions), hashes
        )
        if not record["replay"]["hashes_match"]:
            raise RuntimeError("replay diverged from the recorded engine states")
    if args.out:
        args.out.mkdir(parents=True, exist_ok=False)
        (args.out / "result.json").write_text(json.dumps(record, indent=2) + "\n")
        np.savez_compressed(
            args.out / "actions.npz", requested=actions, applied=applied, hashes=hashes
        )
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", required=True, type=int)
    parser.add_argument(
        "--grasp-fraction",
        type=float,
        default=0.32,
        help="fraction of the shank length from bearing face toward tip",
    )
    parser.add_argument(
        "--release-height",
        type=float,
        default=0.032,
        help="desired signed tip height above the bore mouth, in metres",
    )
    parser.add_argument(
        "--out", type=Path, help="new directory for result.json and actions.npz"
    )
    parser.add_argument(
        "--verify", action="store_true", help="replay actions on a fresh engine"
    )
    args = parser.parse_args()
    record = rollout(engine.load(), args)
    met = [
        s["goal"]["part"] for s in record["official_final_eval"]["goals"] if s["met"]
    ]
    print(
        f"seed={args.seed} steps={record['steps']} met={met} score={record['official_score_at_stop']}"
    )


if __name__ == "__main__":
    main()
