"""Ground one size-selected nut in the tray using the public photographs."""
import re

import cv2
import numpy as np

from fastener_goals import grounding
from fixture import perception
from kinematics import HOME, TABLE_Z
from registration import _silhouette_fit
from kit_choice import choose, kit_models, tray_from_registration
from tray import goal_wrist_camera
from vision import decode


TRAY = re.compile(r"(?:place|put|move) the (m24|m30|m36|larger|smaller) nut (?:in|into) the tray")


def tray_selector(instruction):
    match = TRAY.fullmatch(" ".join(instruction.lower().rstrip(".! ").split()))
    return match.group(1) if match else None


def occupied_tray(wrist, tray):
    # The public goal picture is taken at the published wrist pose. Check the
    # tray floor for a compact neutral part surrounded by the cyan fixture.
    image = decode(wrist).astype(float)
    mask = grounding.fixture(image).astype("uint8")
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return False
    contour = max(contours, key=cv2.contourArea)
    cameras = [goal_wrist_camera(q) for q in (HOME, None)]
    fits = [_silhouette_fit(contour, mask.shape, tray, camera) for camera in cameras]
    if max(fits) < .65 or abs(fits[0] - fits[1]) < .05:
        return False
    camera = cameras[int(np.argmax(fits))]
    u, v = np.rint(perception._project(np.r_[tray[0], TABLE_Z + .025], camera)).astype(int)
    if not (14 <= u < image.shape[1]-14 and 14 <= v < image.shape[0]-14):
        return False
    roi = image[v-14:v+15, u-14:u+15]
    neutral = (np.ptp(roi, axis=2) < 44) & (roi.mean(2) > 95)
    return neutral[6:-6, 6:-6].mean() >= .40 and grounding.fixture(roi).mean() >= .12


def placement(obs, selector):
    wrist = obs["goal"]["wrist"]
    tray = tray_from_registration(wrist)
    if tray is None or not occupied_tray(wrist, tray):
        return [], [], "tray occupancy unconfirmed"
    inventory, camera = grounding.inventory(obs, outlines=kit_models())
    source = choose(selector, inventory, tray[0])
    if source is None:
        return [], inventory, "nut source unconfirmed"
    pose = perception._fit(source.pixels, camera, "nut", "side", obs)
    pose["xy"] = source.xy.copy()
    return [grounding.Placement("nut", "tray", pose, source, tray[0], tray[1], TABLE_Z + .052)], inventory, None
