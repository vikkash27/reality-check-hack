"""Choose the public goal-camera pose that reprojects the measured fixture into its RGB mask."""
import cv2
import numpy as np

from kinematics import HOME, TABLE_Z
from vision import fixture


def _silhouette_fit(contour, shape, target, camera):
    tray, heading = target
    along = np.array([np.cos(heading), np.sin(heading)])
    inward = np.array([-along[1], along[0]])
    # The long edge is 230 mm. The tall block ends at x=-.026 and
    # x=.125 in the drawing. The low tray extends to x=-.125.
    xyz = np.array([
        [*(tray + width * along + depth * inward), TABLE_Z + height]
        for width in (-.115, .115)
        for depth, height in ((-.1985, .115), (-.0475, .115), (.0515, .022),
                              (-.1985, 0.), (.0515, 0.))
    ])
    eye, axes, focal = camera
    local = (xyz - eye) @ axes
    if np.any(local[:, 2] <= 0.):
        return 0.
    uv = local[:, :2] / local[:, 2:] * [focal, -focal] + [319.5, 179.5]
    predicted = np.zeros(shape, np.uint8)
    cv2.fillConvexPoly(predicted, cv2.convexHull(np.rint(uv).astype(np.int32)), 1)
    observed = np.zeros_like(predicted)
    cv2.drawContours(observed, [contour], -1, 1, cv2.FILLED)
    intersection = np.count_nonzero(predicted & observed)
    return intersection / max(1, np.count_nonzero(predicted | observed))


def registered_target(image, calibration_q, estimate, camera_for_pose):
    """Require the measured edge and agreement with the whole visible fixture."""
    mask = fixture(image).astype(np.uint8)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    contour = max(contours, key=cv2.contourArea)
    best_fit, best = .65, None
    for q in (calibration_q, HOME):
        target = estimate(image, q)
        if target is not None:
            fit = _silhouette_fit(contour, mask.shape, target, camera_for_pose(q))
            if fit > best_fit:
                best_fit, best = fit, target
    return best
