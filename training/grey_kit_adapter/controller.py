"""Keep the scripted executor's commanded target consistent with the served prefix."""

import numpy as np


def early(stage, step):
    return step < 24 and stage.split("/")[-1] in {
        "approach",
        "head_approach",
        "observe",
    }


def apply_heading(controller, wire, heading, step):
    from challenger import JOINT_LIMITS

    rows = wire.get("actions", [wire])
    n = min(6, len(rows), 24 - step)
    old = np.array([row["values"] for row in rows[:n]])
    v = np.asarray(heading, dtype=float)
    if v.shape != (6,) or not np.isfinite(v).all() or (np.abs(v) > 0.050001).any():
        raise ValueError("Invalid learned heading")
    # Every changed row receives its own dict. Scripted chunks may reuse the same dict.
    updated = [dict(row, values=v.tolist()) for row in rows[:n]] + list(rows[n:])
    change = (v - old).sum(0)
    script = controller.original
    if controller.goal is not None:
        targets = [controller.controller]
    elif script.fixture:
        targets = [script, script.active]
    else:
        targets = [script.baseline.executor.active]
    for target in targets:
        target.command = np.clip(target.command + change, -JOINT_LIMITS, JOINT_LIMITS)
    return dict(wire, actions=updated) if "actions" in wire else updated[0]


class Handoff:
    def __init__(self, controller, predict):
        self.controller = controller
        self.predict = predict
        self.last = None

    def act(self, obs):
        key = (obs["episode_id"], obs["step"])
        if key == self.last:
            return self.response
        wire = self.controller.act(obs)
        if self.predict is not None and early(
            self.controller.diagnostics()["stage"], obs["step"]
        ):
            wire = apply_heading(self.controller, wire, self.predict(obs), obs["step"])
        self.last, self.response = key, wire
        return wire
