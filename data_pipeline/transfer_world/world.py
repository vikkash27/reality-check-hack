"""Headless-first native MuJoCo interface for team and participant-pack cases."""

from __future__ import annotations

import math
from dataclasses import asdict
from pathlib import Path

import numpy as np

from data_pipeline.sim.engine import load, task_env

from .catalog import Case, layout
from .geometry import build_model

CAMERAS = ("wrist", "left", "right")
HOLD = 6


class TransferWorld:
    def __init__(self, case: Case, engine_dir=None, width=640, height=360):
        self.case = case
        self.eng = load(engine_dir)
        try:
            from rc_engine.arm_limits import SafetyBox
        except ImportError as exc:
            raise RuntimeError(
                "TransferWorld requires a practice engine with SafetyBox (60b22ac or later)"
            ) from exc

        self.mj = self.eng.mujoco
        self.width, self.height = width, height
        self._renderer = None
        self._pack = None
        self._scene = None
        self._goals_rgb = None
        if case.source == "pack":
            self._pack = task_env(self.eng, case.family)
            self._pack.render = False
        else:
            from rc_engine import embodiment as robot
            from rc_engine.arm_limits import SpeedScaler

            self._scene = layout(case)
            self.model = build_model(self._scene, case.feasible, width, height)
            self.data = self.mj.MjData(self.model)
            self.goal_data = self.mj.MjData(self.model)
            self.tip = self.model.site(robot.GRIPPERFRAME).id
            self._grip_joint = self.model.joint(robot.GRIPPER_JOINT).id
            self._grip_act = self.model.actuator(robot.GRIPPER_ACTUATOR).id
            self._speed = SpeedScaler(self.model, 0.05)
            self._box = SafetyBox(self.model)
            self._home = np.array(robot.HOME_Q)
            self._gain_ratio = np.divide(robot.ARM_KV, robot.ARM_KP)
            self._robot_root = self.model.body_rootid[self.model.body("base_link").id]
        self.steps = 0

    def reset(self):
        self.steps = self._hold = self._order_count = 0
        self.applied_rows: list[tuple[float, ...]] = []
        self._goals_rgb = None
        if self._pack:
            env = self._pack
            env.reset(self.case.seed)
            self.model, self.data, self.goal_data = env.model, env.data, env._goal_data
            self.tip, self.target = env.tip, env.target
            self.instruction = env.spec.sentence()
            ev = env.evaluate()
            self._score = self._result(False, ev.counted, len(ev.goals), ev.counted / len(ev.goals))
            return
        m, d = self.model, self.data
        self.mj.mj_resetData(m, d)
        self.target = self._home.copy()
        self._cmd = self._home.copy()
        d.qpos[:6] = d.ctrl[:6] = self._home
        d.ctrl[self._grip_act] = m.actuator_ctrlrange[self._grip_act, 0]
        d.qpos[m.jnt_qposadr[self._grip_joint]] = m.jnt_range[self._grip_joint, 1]
        self.mj.mj_step(m, d, nstep=40)
        self.mj.mj_forward(m, d)
        self.mj.mj_copyData(self.goal_data, m, d)
        self._place_goal_reference(self.goal_data)
        self.instruction = self._scene.instruction
        self._start_distances = [
            max(0.01, np.linalg.norm(d.body(g.object).xpos - g.target)) for g in self._scene.goals
        ]
        self._prev_met = [False] * len(self._scene.goals)
        self._score = self._team_score(advance=False)

    def _place_goal_reference(self, data):
        """Reference photography uses a separate state, including the counterfactual for anchors."""
        for goal in self._scene.goals:
            body = self.model.body(goal.object)
            q = (
                (1.0, 0.0, 0.0, 0.0)
                if goal.yaw is None
                else (math.cos(goal.yaw / 2), 0.0, 0.0, math.sin(goal.yaw / 2))
            )
            mocap = int(body.mocapid[0])
            if mocap >= 0:
                data.mocap_pos[mocap] = goal.target
                data.mocap_quat[mocap] = q
            else:
                j = self.model.joint(goal.object + "_free")
                address = int(j.qposadr[0])
                data.qpos[address : address + 7] = [*goal.target, *q]
        data.qvel[:] = 0.0
        self.mj.mj_forward(self.model, data)

    def proprio(self):
        from rc_engine import cell

        m, d = self.model, self.data
        if self._pack:
            grip_joint = m.joint("gripper/right_driver_joint").id
        else:
            grip_joint = self._grip_joint
        closed, opened = m.jnt_range[grip_joint]
        gripper = np.clip((d.qpos[m.jnt_qposadr[grip_joint]] - closed) / (opened - closed), 0.0, 1.0)
        quat = np.zeros(4)
        self.mj.mju_mat2Quat(quat, d.site_xmat[self.tip])
        return {
            "joint_pos": d.qpos[:6].tolist(),
            "joint_vel": d.qvel[:6].tolist(),
            "gripper": float(gripper),
            "ee_pos": (d.site_xpos[self.tip] - [0, 0, cell.BASE_Z]).tolist(),
            "ee_quat": quat.tolist(),
        }

    def _render_data(self, data):
        if self._renderer is None:
            self._renderer = self.mj.Renderer(self.model, height=self.height, width=self.width)
        result = {}
        for camera in CAMERAS:
            self._renderer.update_scene(data, camera=camera)
            result[camera] = self._renderer.render().copy()
        return result

    def render(self):
        return self._render_data(self.data)

    def observe(self):
        if self._goals_rgb is None:
            self._goals_rgb = self._render_data(self.goal_data)
        return {
            "instruction": self.instruction,
            "images": self.render(),
            "proprio": self.proprio(),
            "goal": {k: v.copy() for k, v in self._goals_rgb.items()},
        }

    def export_views(self, directory):
        from PIL import Image

        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        obs = self.observe()
        for key, prefix in (("images", ""), ("goal", "goal-")):
            for camera, rgb in obs[key].items():
                Image.fromarray(rgb).save(directory / f"{prefix}{camera}.jpg", quality=90, subsampling=0)

    def teacher_scene(self):
        from rc_engine import cell

        if self._pack:
            e = self._pack
            objects = {}
            for name in (*[p.name for p in e.task.parts], *e.active_clutter):
                part = e._parts[name].part
                body_id = e.part_body[name]
                objects[name] = {
                    "position": self.data.xpos[body_id].tolist(),
                    "shape": part.part_id,
                    "color": "grey",
                    "half_height": part.lying_radius,
                    "body_id": body_id,
                }
            goals = []
            for g in e.task.goals:
                xyz, quat = e.seated_pose(g, *e._tray_slots().get(g.part, (0, 1)))
                goals.append(
                    {
                        "object": g.part,
                        "target": xyz.tolist(),
                        "quaternion": quat.tolist(),
                        "support": g.seat,
                        "yaw": None,
                        "tolerance": None,
                    }
                )
            return {
                "objects": objects,
                "goals": goals,
                "ordered": bool(e.task.ordered),
                "base_z": cell.BASE_Z,
            }
        objects = {}
        for obj in self._scene.items:
            body = self.data.body(obj.name)
            objects[obj.name] = {
                "position": body.xpos.tolist(),
                "shape": obj.shape,
                "color": obj.color,
                "half_height": obj.half_height,
                "body_id": body.id,
            }
        return {
            "objects": objects,
            "goals": [asdict(g) for g in self._scene.goals],
            "ordered": self._scene.ordered,
            "base_z": cell.BASE_Z,
        }

    def step(self, action):
        """Apply one complete control row. A terminal episode must be reset before stepping."""
        if self._score["done"]:
            raise RuntimeError("episode is done; call reset before stepping")
        row = np.asarray(action, dtype=float)
        if row.shape != (7,) or not np.isfinite(row).all():
            raise ValueError("expected six finite joint increments and one gripper target")
        delta = np.clip(row[:6], -0.05, 0.05)
        opening = float(np.clip(row[6], 0.0, 1.0))
        before = self.target.copy()
        stop = None
        if self._pack:
            result = self._pack.step(self.eng.schema.JointDelta(delta.tolist(), opening))
            self.steps = self._pack.step_count
            self.target = self._pack.target
            ev = self._pack.last_eval
            self._score = self._result(
                result.success, ev.counted, len(ev.goals), ev.counted / len(ev.goals)
            )
            self._score["done"] = result.done or self._score["done"]
            stop = (result.limits or {}).get("protective_stop")
        else:
            m, d = self.model, self.data
            lo, hi = m.actuator_ctrlrange[:6].T
            delta = np.clip(self.target + delta, lo, hi) - self.target
            scale, _, _ = self._speed.scale_step(self.target, delta)
            delta *= scale
            self.target = self.target + delta
            opened, closed = m.actuator_ctrlrange[self._grip_act]
            d.ctrl[self._grip_act] = closed + opening * (opened - closed)
            feedforward = self._gain_ratio * (delta / 0.05)
            # The first violation wins. Finish this row, including its remaining physics substeps.
            violation = None
            for _ in range(10):
                self._cmd += 0.05 * (self.target - self._cmd)
                d.ctrl[:6] = np.clip(self._cmd + feedforward, lo, hi)
                self.mj.mj_step(m, d)
                violation = violation or self._box.check(d)
            self.mj.mj_forward(m, d)
            violation = violation or self._box.check(d)
            self.steps += 1
            if violation is not None:
                limit, value = violation
                stop = {"limit": limit, "value": round(value, 3), "step": self.steps}
            self._score = self._team_score(advance=True)
        self.applied_rows.append((*(self.target - before).tolist(), opening))
        if stop is not None:
            self._score.update(done=True, success=False, protective_stop=dict(stop), end_reason="protective_stop")
        elif self._score["done"]:
            self._score["end_reason"] = "done" if self._score["success"] else "step_limit"
        return self.score()

    def _result(self, success, placed, total, progress):
        return {
            "success": bool(success),
            "placed": int(placed),
            "total": int(total),
            "progress": float(progress),
            "steps": self.steps,
            "done": bool(success or self.steps >= 1200),
        }

    def _team_score(self, *, advance):
        m, d = self.model, self.data
        # Only active contacts involving the correct support count. A grasp at the target cannot pass.
        touching = set()
        robot_contacts = set()
        for contact in d.contact:
            if contact.dist > 0.0005:
                continue
            a, b = (int(m.geom_bodyid[g]) for g in contact.geom)
            touching.add(tuple(sorted((a, b))))
            if m.body_rootid[a] == self._robot_root:
                robot_contacts.add(b)
            if m.body_rootid[b] == self._robot_root:
                robot_contacts.add(a)
        met, fractions = [], []
        for goal, initial in zip(self._scene.goals, self._start_distances):
            body = d.body(goal.object)
            err = body.xpos - goal.target
            good = (
                np.linalg.norm(err[:2]) <= goal.tolerance
                and abs(err[2]) < 0.006
                and body.id not in robot_contacts
                and np.linalg.norm(body.cvel[:3]) < 0.65
                and np.linalg.norm(body.cvel[3:]) < 0.035
                and tuple(sorted((body.id, m.body(goal.support).id))) in touching
            )
            if goal.yaw is not None:
                # ±x are equivalent for rods and barbells. Test the 3-D long axis.
                axis = body.xmat.reshape(3, 3)[:, 0]
                good &= abs(np.dot(axis, [math.cos(goal.yaw), math.sin(goal.yaw), 0.0])) >= math.cos(
                    0.17
                )
            if goal.upright:
                good &= body.xmat[8] >= math.cos(0.15)
            met.append(bool(good))
            fractions.append(float(np.clip(1 - np.linalg.norm(err) / initial, 0.0, 1.0)))
        clear = True
        assigned = {g.object for g in self._scene.goals}
        for obj in self._scene.items:
            if obj.name in assigned:
                continue
            for g in self._scene.goals:
                # Reject every decoy touching or occupying the required receptacle.
                bid, sid = m.body(obj.name).id, m.body(g.support).id
                on_seat = tuple(sorted((bid, sid))) in touching
                if on_seat:
                    clear = False
        if self._scene.ordered and advance:
            # An early second placement must leave the seat and re-enter after the first.
            k = self._order_count
            if k < len(met) and met[k] and not self._prev_met[k] and all(met[:k]):
                self._order_count += 1
        counted = sum(met[: self._order_count]) if self._scene.ordered else sum(met)
        if advance:
            self._prev_met = met
            self._hold = self._hold + 1 if counted == len(met) and clear else 0
        result = self._result(self._hold >= HOLD, counted if clear else 0, len(met), np.mean(fractions))
        return dict(**result, hold_steps=self._hold, decoys_clear=clear)

    def score(self):
        result = self._score.copy()
        if "protective_stop" in result:
            result["protective_stop"] = result["protective_stop"].copy()
        return result

    def close(self):
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None
        if self._pack:
            self._pack.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
