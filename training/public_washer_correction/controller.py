"""Attach a single observation-conditioned waypoint correction to the pinned washer executor."""

import base64
import hashlib

import numpy as np


def frame(arm, obs):
    image = base64.b64decode(obs["images"]["wrist"], validate=True)
    return dict(
        jpeg=image,
        sha256=hashlib.sha256(image).hexdigest(),
        gripper=float(obs["proprio"]["gripper"]),
        heading=float(arm.heading),
    )


def rotation(heading):
    c, s = np.cos(heading), np.sin(heading)
    return np.array([[c, -s], [s, c]])


def bounded(vector):
    vector = np.asarray(vector, dtype=np.float64)
    if vector.shape != (2,) or not np.isfinite(vector).all():
        raise ValueError("invalid release correction")
    return vector * min(1.0, 0.03 / max(1e-12, np.linalg.norm(vector)))


def install(policy, choose):
    """The original act cache handles retries. The tray estimate is recomputed on each reset."""
    arm = policy.original.baseline.executor.washer
    original_step = arm.washer_step
    last_episode = None

    def washer_step(obs):
        nonlocal last_episode
        if arm.stage == "release" and last_episode != obs["episode_id"]:
            sample = frame(arm, obs)
            delta = bounded(choose(sample))
            arm.tray = np.asarray(arm.tray) + rotation(arm.heading) @ delta
            last_episode = obs["episode_id"]
        return original_step(obs)

    arm.washer_step = washer_step
