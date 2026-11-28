"""Frozen learned waypoint heads driven by the grey-fastener camera localiser (no refit).

Runs inside a staged fastener export: `fastener_goals.grounding` and `fixture.intent`
are its top-level modules. The policy sees only the instruction, six JPEGs and
measured proprioception; the episode key is opaque.
"""
import numpy as np

from evaluation.challengers.vision_ik.kinematics import TABLE_Z, arm
from training.learned_control.policy import PHASES, LearnedController, features, tokens

# Declared before any rollout. ISO 4032 M30 nut height is 25.6 mm and its
# width across flats is 46 mm. The tray floor lifts the released nut slightly.
NUT_TOP = {"flat": TABLE_Z + .0256}
NUT_TOP_EDGE = TABLE_Z + .046
TRAY_LIFT = .005


def chunk(rows):
    return {"type": "action_chunk", "actions": [
        {"type": "joint_delta", "values": [float(v) for v in row[:6]], "gripper": float(row[6])}
        for row in rows]}


def landmarks(placement):
    top = NUT_TOP.get(placement.part["pose"], NUT_TOP_EDGE)
    source = np.r_[np.asarray(placement.part["xy"], float), top]
    goal = np.r_[np.asarray(placement.target, float), top + TRAY_LIFT]
    return {"images": source, "goal": goal}


class GreyController(LearnedController):
    def start(self, points, instruction, proprio):
        words = tokens(instruction)
        sides = ("images",) * 4 + ("goal",) * 3
        self.plan = np.stack([features(points[s], words, self.vocabulary) @ w
                              for s, w in zip(sides, self.coef, strict=True)])
        self.command = np.asarray(proprio["joint_pos"], float).copy()
        axis = arm(self.command)[1][:, 0]
        self.heading = np.arctan2(axis[1], axis[0])
        self.status = PHASES[0]


class GreyWaypointPolicy:
    def __init__(self, weights):
        self.weights = weights
        self.episode = None

    def load(self):
        pass

    def _start(self, obs):
        from fastener_goals.grounding import ground
        from fixture.intent import route_instruction
        self.episode = obs["episode_id"]
        self.controller = GreyController(self.weights)
        self.constraints, self.inventory, self.reason = [], [], None
        plan = route_instruction(obs["instruction"])
        if not plan.ok:
            self.reason = "unparsed instruction"
        else:
            self.constraints, self.inventory, self.reason = ground(plan, obs)
        if self.reason is None and [(c.kind, c.seat) for c in self.constraints] != [("nut", "tray")]:
            self.reason = "not a single nut-to-tray placement"
        if self.reason is None:
            self.points = landmarks(self.constraints[0])
            self.controller.start(self.points, obs["instruction"], obs["proprio"])
        else:
            self.controller.status = "unresolved"

    def act(self, obs):
        if self.episode != obs["episode_id"]:
            self._start(obs)
        proprio = {k: np.asarray(v, float) for k, v in obs["proprio"].items()}
        return chunk(self.controller.act({"proprio": proprio}))

    def diagnostics(self):
        c = self.controller
        return dict(stage=c.status, grounding_reason=self.reason, finished=[],
                    inventory=[row.summary() for row in self.inventory],
                    plan=None if c.plan is None else np.round(c.plan, 4).tolist(),
                    placements=[dict(kind=p.kind, seat=p.seat, source_xy=np.round(p.part["xy"], 5).tolist(),
                                     target_xy=np.round(p.target, 5).tolist(), pose=p.part["pose"],
                                     size=p.source.size) for p in self.constraints])


class SwappedGoal:
    """Negative control: replace the goal photographs with a donor layout's goal."""

    def __init__(self, policy, goal):
        self.policy, self.goal = policy, goal

    def load(self):
        self.policy.load()

    def act(self, obs):
        return self.policy.act({**obs, "goal": self.goal})

    def diagnostics(self):
        return self.policy.diagnostics()
