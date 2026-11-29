"""Evaluator-only contacts at the first and peak high-force physics substeps."""

from contextlib import contextmanager
from unittest.mock import patch

import mujoco
import numpy as np


class ContactTrace:
    def __init__(self, env, phase, minimum_raw_tcp_n=90.0):
        self.env = env
        self.phase = phase
        self.minimum_raw_tcp_n = float(minimum_raw_tcp_n)
        self.first = None
        self.peak = None
        self.first_by_phase = {}
        self.last_step = None
        self.substep = 0
        self.samples = 0
        self.error = None
        self._force = np.zeros(6)

    def _named(self, kind, number):
        return mujoco.mj_id2name(self.env.model, kind, int(number)) or f"#{number}"

    def _contacts(self, data):
        model = self.env.model
        rows = []
        for index in range(int(data.ncon)):
            contact = data.contact[index]
            g1, g2 = int(contact.geom[0]), int(contact.geom[1])
            if min(g1, g2) < 0:
                continue
            mujoco.mj_contactForce(model, data, index, self._force)
            magnitude = float(np.linalg.norm(self._force[:3]))
            if magnitude <= 0.01:
                continue
            rows.append(
                {
                    "geoms": [
                        self._named(mujoco.mjtObj.mjOBJ_GEOM, g) for g in (g1, g2)
                    ],
                    "bodies": [
                        self._named(mujoco.mjtObj.mjOBJ_BODY, model.geom_bodyid[g])
                        for g in (g1, g2)
                    ],
                    "touches_gripper": [
                        bool(self.env._safety.gripper_geom[g]) for g in (g1, g2)
                    ],
                    "normal_force_n": float(self._force[0]),
                    "local_force_magnitude_n": magnitude,
                    "position_world": np.asarray(contact.pos).tolist(),
                }
            )
        rows.sort(key=lambda row: -row["local_force_magnitude_n"])
        return rows[:12]

    def _observe(self, data, measured):
        step = self.env.step_count + 1
        if step != self.last_step:
            self.last_step, self.substep = step, 0
        self.substep += 1
        raw = float(measured[0])
        if raw < self.minimum_raw_tcp_n:
            return
        self.samples += 1
        phase = str(self.phase())
        is_peak = self.peak is None or raw > self.peak["raw_tcp_force_n"]
        if not is_peak and phase in self.first_by_phase:
            return
        record = {
            "step": step,
            "substep": self.substep,
            "phase": phase,
            "simulated_time_s": float(data.time),
            "raw_tcp_force_n": raw,
            "raw_momentum_kg_m_s": float(measured[1]),
            "raw_power_w": float(measured[2]),
            "contact_count": int(data.ncon),
            "contacts": self._contacts(data),
            "measured_joint_pos_rad": np.asarray(data.qpos[:6]).tolist(),
            "commanded_joint_target_rad": np.asarray(self.env.target).tolist(),
        }
        if self.first is None:
            self.first = record
        if is_peak:
            self.peak = record
        self.first_by_phase.setdefault(phase, record)

    @contextmanager
    def installed(self):
        meter = self.env._safety
        meter_type = type(meter)
        original = meter_type.measure

        def sample(instance, data):
            measured = original(instance, data)
            if instance is meter and data is self.env.data and self.error is None:
                try:
                    self._observe(data, measured)
                except (AttributeError, IndexError, TypeError, ValueError) as exc:
                    self.error = f"{type(exc).__name__}: {exc}"
            return measured

        with patch.object(meter_type, "measure", new=sample):
            yield self

    def report(self):
        return {
            "scope": "wrapped original SafetyMeter.measure; no change to physics or control",
            "capture_error": self.error,
            "minimum_raw_tcp_force_n": self.minimum_raw_tcp_n,
            "raw_substeps_above_threshold": self.samples,
            "first_raw_threshold_crossing": self.first,
            "peak_raw_substep": self.peak,
            "first_raw_crossing_by_phase": self.first_by_phase,
            "organiser_control_step_peaks": dict(self.env.safety_peaks),
            "organiser_protective_stop": self.env.protective_stop,
        }


def run_contact_case(task, source, pack, bundle, seed):
    """Capture dynamics-only train evidence without altering the controller."""
    from contextlib import ExitStack

    from .exact_pose_diagnostic import ExactObservationController, run_case, setup

    setup(source, pack)
    from rc_engine.tasks.tabletop import TabletopEnv

    reset, close = TabletopEnv.reset, TabletopEnv.close
    act = ExactObservationController.act
    phase = "observe"
    tracer = None
    evidence = None
    with ExitStack() as stack:

        def capture_reset(env, *args, **kwargs):
            nonlocal tracer
            observation = reset(env, *args, **kwargs)
            tracer = stack.enter_context(ContactTrace(env, lambda: phase).installed())
            return observation

        def capture_act(controller, *args, **kwargs):
            nonlocal phase
            action = act(controller, *args, **kwargs)
            phase = controller.diagnostics()["phase"]
            return action

        def capture_close(env):
            nonlocal evidence
            if tracer is not None and tracer.env is env:
                evidence = tracer.report()
            return close(env)

        stack.enter_context(patch.object(TabletopEnv, "reset", new=capture_reset))
        stack.enter_context(
            patch.object(ExactObservationController, "act", new=capture_act)
        )
        stack.enter_context(patch.object(TabletopEnv, "close", new=capture_close))
        row = run_case(task, source, pack, bundle, False, seed, "train")
    row["contact_trace"] = evidence
    return row
