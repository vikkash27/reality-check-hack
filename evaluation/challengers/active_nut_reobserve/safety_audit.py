"""Evaluator-only phase annotations around the organiser's protective checks."""
from collections import Counter
import math

from rc_engine.arm_limits import JOINT_RANGES, SAFETY_LIMITS, box_margin


class SafetyAudit:
    def __init__(self):
        self.means = {}
        self.crossings = {}
        self.stop = None
        self.max_flange = None
        self.min_box = None
        self.min_joint = {}
        self.phase = {"phase_before": "episode_start", "phase_after": "episode_start"}
        self.control_phases = Counter()
        self.peak_command_rad = 0.
        self.gripper_min, self.gripper_max = 1., 0.

    def annotate(self, step, value):
        return dict(value=value, step=step, **self.phase)

    def attach(self, env):
        if not env.enforce_safety_stop:
            raise ValueError("Protective-stop enforcement is required")
        check = env._check_box
        box = env._box

        def observe(data):
            check(data)
            step = env.step_count + 1
            speed = box.speed(data)
            if self.max_flange is None or speed > self.max_flange["value"]:
                self.max_flange = self.annotate(step, speed)
            margin = box_margin(box.points(data))
            if self.min_box is None or margin < self.min_box["value"]:
                self.min_box = self.annotate(step, margin)
            for key, (index, (lo, hi)) in JOINT_RANGES.items():
                position = data.qpos[box.qadr[index]]
                margin_deg = math.degrees(min(position - lo, hi - position))
                if key not in self.min_joint or margin_deg < self.min_joint[key]["value"]:
                    self.min_joint[key] = self.annotate(step, margin_deg)

        env._check_box = observe

    def chunk(self, before, after):
        self.phase = {"phase_before": before, "phase_after": after}

    def step(self, env, action, result):
        step = env.step_count
        self.control_phases[self.phase["phase_before"] or "unlabelled"] += 1
        self.peak_command_rad = max(self.peak_command_rad, max(abs(v) for v in action.values))
        self.gripper_min = min(self.gripper_min, action.gripper)
        self.gripper_max = max(self.gripper_max, action.gripper)
        for key, value in result.limits["safety_peaks"].items():
            if key not in self.means or value > self.means[key]["value"]:
                self.means[key] = self.annotate(step, value)
            if value > SAFETY_LIMITS[key] and key not in self.crossings:
                self.crossings[key] = self.annotate(step, value)
        if env.protective_stop is not None and self.stop is None:
            self.stop = dict(env.protective_stop, **self.phase)

    def report(self):
        return dict(step_mean_peaks=self.means, threshold_crossings=self.crossings,
                    protective_stop=self.stop, flange_peak_m_s=self.max_flange,
                    box_margin_min_m=self.min_box, joint_margins_min_deg=self.min_joint,
                    commanded_phase_steps=dict(self.control_phases),
                    max_commanded_increment_rad=self.peak_command_rad,
                    gripper_command_range=[self.gripper_min, self.gripper_max])
