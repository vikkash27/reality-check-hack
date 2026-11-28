"""M24 toppling and reacquisition from the participant's camera packet."""
import numpy as np

from fixture import perception
from kinematics import TABLE_Z, wrist_camera, on_plane
from vision import decode


def unique_source(placement, inventory):
    """Require a single changed source and enough space to make the short sweep."""
    chosen = placement.source
    if chosen.changed < .60:
        return False
    for part in inventory:
        distance = np.linalg.norm(part.xy - chosen.xy)
        if distance < .001:
            continue
        if part.changed > chosen.changed - .20 or distance < .065:
            return False
    return True


def wrist_edge(obs, side_xy):
    # Shadows and the visible faces can merge at the stock blob threshold.
    # Compare silhouettes at two thresholds against the M24 drawing. Only
    # accept a bore axis when the edge fit beats the face-up alternative.
    cam = wrist_camera(obs["proprio"])
    rgb = decode(obs["images"]["wrist"]).astype(np.int16)
    neutral = np.ptp(rgb, axis=2) < 44
    gray = rgb.mean(2)
    fits = []
    for threshold in (106, 125):
        for px in perception._components(neutral & (gray > threshold), 90):
            if np.any(px.min(0) < 2) or np.any(px.max(0) > [637, 357]):
                continue
            xy = on_plane(px.mean(0), cam, TABLE_Z + .018)[0, :2]
            if np.linalg.norm(xy - side_xy) > .024:
                continue
            fit = perception._fit(px, cam, "nut", "wrist", obs, nut_size=24)
            if (fit["pose"] == "on_edge" and fit["error_px"] <= 5.5
                    and fit["margin_px"] >= 1.5 and np.linalg.norm(fit["xy"] - side_xy) < .024):
                fits.append(fit)
    return min(fits, key=lambda fit: fit["error_px"], default=None)


def sweep_direction(xy, axis, others):
    """Check both signs of the bore axis for closed approach and open-jaw landing."""
    if axis[0] < 0:
        axis = -axis
    def clearance(direction):
        # Closed tool approaches from behind. The reopened gripper at reacquisition
        # needs more clearance than the closed fingertips at the starting waypoint.
        delta = np.asarray(others).reshape(-1, 2) - xy
        along = np.clip(delta @ direction, -.064, .025)
        sweep = np.linalg.norm(delta - along[:, None] * direction, axis=1) - .044
        landing = np.linalg.norm(delta - .050 * direction, axis=1) - .093
        return min(sweep.min(initial=1.), landing.min(initial=1.))
    signed = max((axis, -axis), key=clearance)
    return signed if clearance(signed) > 0 else None
