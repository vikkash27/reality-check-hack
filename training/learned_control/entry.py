"""Isolated organiser-contract entry for the research snapshot."""

import base64
import copy
import os
from pathlib import Path

import cv2
import numpy as np

from policy.entrypoint import TeamPolicy

from .policy import LearnedController, VIEWS


def rgb_views(images):
    views = {}
    for name in VIEWS:
        data = np.frombuffer(base64.b64decode(images[name], validate=True), dtype=np.uint8)
        bgr = cv2.imdecode(data, cv2.IMREAD_COLOR)
        if bgr is None:
            raise ValueError("Invalid JPEG observation")
        views[name] = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    return views


class WaypointBackend:
    def __init__(self, root):
        self.template = LearnedController(root / "model.npz")
        self.controller = None

    def reset(self, episode_id):
        self.controller = copy.deepcopy(self.template)

    def predict_actions(self, obs):
        packet = {"instruction": obs["instruction"], "proprio": obs["proprio"]}
        # Reset photographs ground this model's plan; subsequent feedback is proprioceptive.
        if self.controller.status == "reset":
            for group in ("images", "goal"):
                packet[group] = rgb_views(obs[group])
        return self.controller.act(packet).tolist()


class WaypointPolicy(TeamPolicy):
    def load(self):
        with self._lock:
            self._backend = None
            self._actions.clear()
            self._episode_id = None
            self._last_step = -1
            self._chunk_size = LearnedController.period
            self._backend = WaypointBackend(Path(os.environ.get("RC_WEIGHTS_DIR") or "/weights"))
