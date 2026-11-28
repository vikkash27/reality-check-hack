"""ACT training view over a single published LeRobot split."""

import numpy as np

from .raw import ROLES, require, starts


class DecisionDataset:
    """Only expose participant tensors and real, within-episode action chunks."""

    def __init__(self, root, horizon=8, goals=False):
        from lerobot.datasets import LeRobotDataset

        require(horizon > 0, "Invalid action horizon")
        self.dataset = LeRobotDataset(
            "private/act-bolt",
            root=root,
            video_backend="pyav",
            delta_timestamps={"action": [i / 20 for i in range(horizon)]},
        )
        self.indices = []
        for ep in self.dataset.meta.episodes:
            frames = starts(np.array(ep["call_step"]), ep["length"], horizon)
            self.indices.extend((ep["dataset_from_index"] + frames).tolist())
        self.keys = ["observation.state", "action", "action_is_pad"]
        self.keys.extend("observation.images." + r for r in ROLES)
        if goals:
            self.keys.extend("observation.images.goal_" + r for r in ROLES)

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, index):
        item = self.dataset[self.indices[index]]
        require(
            bool(item["camera_fresh"]) and not item["action_is_pad"].any(),
            "Invalid chunk start",
        )
        return {key: item[key] for key in self.keys}
