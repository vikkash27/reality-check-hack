"""Reuse public nut silhouettes and bore fits for local posture verification."""
import numpy as np

from fastener_goals import grounding
from fixture import perception
from fixture.nut import flat_rim
from kit_choice import NUT_MM, kit_models
from kinematics import TABLE_Z, on_plane, wrist_camera
from vision import decode


SIZES = (24, 30, 36)


def wrist_evidence(obs, prior):
    detection = perception._wrist_blob(obs, "nut", prior)
    if detection is None:
        return None
    fits = []
    for size in SIZES:
        pose = perception._fit(*detection, "nut", "wrist", obs, nut_size=size)
        if np.linalg.norm(pose["xy"] - prior) > .033:
            continue
        width, height = np.array(NUT_MM[size]) / 1000
        rim = flat_rim(obs, pose["xy"], width, height)
        consistent_rim = bool(rim is not None and np.linalg.norm(rim[0] - pose["xy"]) < .012)
        if pose["pose"] == "on_edge" and pose["margin_px"] >= 1.45:
            consistent_rim = False
        if consistent_rim:
            pose = dict(pose, pose="lying", xy=rim[0], yaw=rim[1])
        fits.append(dict(pose, size=size, rim=consistent_rim))
    if not fits:
        return None
    best = min(fits, key=lambda row: row["error_px"] - (1.1 if row["rim"] else 0))
    if best["error_px"] > 4.5 or (not best["rim"] and best["margin_px"] < .85):
        return None
    return best


def agree(first, second):
    if first is None or second is None or first["pose"] != second["pose"]:
        return None
    if np.linalg.norm(first["xy"] - second["xy"]) > .023:
        return None
    if first["size"] != second["size"]:
        return None
    if second["pose"] == "on_edge":
        diff = (first["yaw"] - second["yaw"] + np.pi / 2) % np.pi - np.pi / 2
        if abs(diff) > np.deg2rad(28):
            return None
    return min((first, second), key=lambda row: row["error_px"] - (1.1 if row["rim"] else 0))


def comparison_candidates(obs, anchor):
    """Search only separate, visible tabletop components in the live wrist view."""
    camera = wrist_camera(obs["proprio"])
    image = decode(obs["images"]["wrist"]).astype(np.int16)
    mask = (image.mean(2) > 106) & (np.ptp(image, axis=2) < 44)
    found = []
    for pixels in perception._components(mask, 72):
        if np.any(pixels.min(0) < [10, 10]) or np.any(pixels.max(0) > [629, 349]):
            continue
        centre = on_plane(pixels.mean(0), camera, TABLE_Z + .02)[0, :2]
        if not (.43 < centre[0] < .96 and -.58 < centre[1] < -.10
                and np.linalg.norm(centre - anchor) >= .073):
            continue
        error, kind, size, xy = grounding.classify(pixels, camera, kit_models())
        if kind == "nut" and size in SIZES and error < 3.25:
            fit = wrist_evidence(obs, xy)
            if fit is not None and len(found) < 3:
                found.append(fit)
    return found
