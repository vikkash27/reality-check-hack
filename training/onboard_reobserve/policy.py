"""Onboard participant entry. All decisions are computed during the public /act call."""
import json
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from vision import decode
from evaluation.gemini_phase_planner.primitives import PhasePlannedBolt, PhasePlannedWasher
from transfer_dispatch.policy import TransferDispatchPolicy

from .head import FEATURES, SKILLS, VIEWS, features, geometric, predict, source_pixels


class LocalDecisions:
    def advance(self, obs):
        if self.stage == "detect":
            self.pre_grasp_checked = False
        return super().advance(obs)

    def _init_planner_episode(self, obs):
        super()._init_planner_episode(obs)
        self.sources = {v: source_pixels(decode(obs["images"][v]), decode(obs["goal"][v]))
                        for v in VIEWS[1:]}

    def _query_planner(self, checkpoint, obs):
        current = {v: decode(obs["images"][v]) for v in VIEWS}
        pose = obs["proprio"]
        x = features(current, self.sources, pose["gripper"], pose["ee_pos"][2])
        if self.model is None:
            skill = geometric(x, self.planner_reobserves > 0)
        else:
            skill = predict(self.model, x)
        # Primitive legality only. The classifier does not receive the checkpoint,
        # step, instruction, case ID, or action history.
        if ((checkpoint == "pre_grasp" and skill != "continue")
                or (skill == "retry" and self.planner_retries)
                or (skill == "reobserve" and self.planner_reobserves)):
            skill = "safe_hold"
        self.planner_trace.append({"decision": {"skill": skill}, "features": x.tolist()})
        return SimpleNamespace(skill=skill)


class Bolt(LocalDecisions, PhasePlannedBolt):
    pass


class Washer(LocalDecisions, PhasePlannedWasher):
    pass


class Student(TransferDispatchPolicy):
    use_model = True

    def load(self):
        super().load()
        model = None
        if self.use_model:
            weights = Path(os.environ.get("RC_WEIGHTS_DIR", "/weights"))
            model = json.loads((weights / "reobserve.json").read_text())
            if model["features"] != list(FEATURES) or model["skills"] != list(SKILLS):
                raise ValueError("Incompatible onboard recovery head")
            for key, shape in (("support", (16, len(FEATURES))), ("coefficients", (16, len(SKILLS)))):
                arr = np.asarray(model[key], dtype=float)
                if arr.shape != shape or not np.isfinite(arr).all():
                    raise ValueError("Invalid onboard recovery weights")
        tray = self.original.baseline.executor
        tray.bolt, tray.washer = Bolt(), Washer()
        for skill in (tray.bolt, tray.washer):
            skill.load()
            skill.model = model
        tray.active = tray.washer

    def diagnostics(self):
        diag = super().diagnostics()
        if self.goal is None and not self.original.fixture:
            skill = self.original.baseline.executor.active
            if skill.episode == self.episode:
                diag.update(planner_trace=getattr(skill, "planner_trace", []),
                            planner_retries=getattr(skill, "planner_retries", 0),
                            planner_reobserves=getattr(skill, "planner_reobserves", 0))
        return diag


class Geometric(Student):
    use_model = False
