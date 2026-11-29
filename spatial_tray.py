"""Bind a spatial nut selector to a visually confirmed tray relocation."""
import re

import numpy as np

from fastener_goals import grounding
from fixture import perception
from kit_choice import POCKET_Y, kit_models, tray_from_registration
from kinematics import TABLE_Z
from tray_choice import occupied_tray


REQUEST = re.compile(
    r"(?:place|put|move) the nut (?P<relation>nearer(?: to)?|farther from) the tray"
    r" (?:in|into) the tray"
)


def request(text):
    match = REQUEST.fullmatch(" ".join(text.lower().rstrip(".! ").split()))
    return match["relation"].startswith("nearer") if match else None


def placement(obs, nearer):
    wrist = obs["goal"]["wrist"]
    tray = tray_from_registration(wrist)
    if tray is None or not occupied_tray(wrist, tray):
        return [], [], "tray occupancy unconfirmed"

    inventory, camera = grounding.inventory(obs, outlines=kit_models())
    nuts = [row for row in inventory if row.kind == "nut" and row.size in POCKET_Y]
    ranked = sorted(nuts, key=lambda row: np.linalg.norm(row.xy - tray[0]), reverse=not nearer)
    if len(ranked) < 2:
        return [], inventory, "comparison nut unobserved"
    first, second = ranked[:2]
    gap = abs(np.linalg.norm(first.xy - tray[0]) - np.linalg.norm(second.xy - tray[0]))
    if gap < .035:
        return [], inventory, "ambiguous tray distance"

    # Right-side departure should dominate the other visible nuts. The left
    # tripod often sees neither target at home. Reject when it instead shows
    # substantially stronger departure at another source.
    alternatives = ranked[1:]
    if first.changed < .55 or first.changed - max(row.changed for row in alternatives) < .28:
        return [], inventory, "requested nut departure unconfirmed"
    if max(row.left_support for row in alternatives) - first.left_support > .20:
        return [], inventory, "tripod views disagree on the source"

    pose = perception._fit(first.pixels, camera, "nut", "side", obs)
    pose["xy"] = first.xy.copy()
    target, yaw = tray
    constraint = grounding.Placement("nut", "tray", pose, first, target, yaw, TABLE_Z + .052)
    return [constraint], inventory, None
