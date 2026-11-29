"""Recover a locally split bolt silhouette using metric kit dimensions."""

from __future__ import annotations

import itertools

import numpy as np
from fixture.bolt_identity import footprint
from fixture.perception import _components, _fit
from kinematics import TABLE_Z, on_plane, wrist_camera
from vision import decode


def reacquire_m16(obs, prior):
    image = decode(obs["images"]["wrist"]).astype(np.int16)
    camera = wrist_camera(obs["proprio"])
    prior = np.asarray(prior)
    mask = (image.mean(2) > 90) & (np.ptp(image, axis=2) < 44)
    groups = []
    for pixels in _components(mask, 25):
        if (pixels.min(0) < 3).any() or (pixels.max(0) > [637, 357]).any():
            continue
        points = on_plane(pixels, camera, TABLE_Z + 0.012)[:, :2]
        if np.linalg.norm(points.mean(0) - prior) < 0.07:
            groups.append(pixels)
    choices = []
    for count in (1, 2, 3):
        for subset in itertools.combinations(groups, count):
            pixels = np.concatenate(subset)
            points = on_plane(pixels, camera, TABLE_Z + 0.012)[:, :2]
            width, length = footprint(points)
            if not (
                0.012 < width < 0.038
                and 0.045 < length < 0.078
                and length > 1.7 * width
            ):
                continue
            pose = _fit(pixels, camera, "bolt", "wrist", obs)
            if pose["pose"] != "lying" or np.linalg.norm(pose["xy"] - prior) > 0.065:
                continue
            choices.append(
                (
                    abs(length - 0.060)
                    + 0.5 * abs(width - 0.025)
                    + 0.1 * np.linalg.norm(pose["xy"] - prior),
                    pose,
                )
            )
    return min(choices, key=lambda item: item[0])[1] if choices else None
