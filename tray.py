"""Camera-only tray destination for the public cyan fixture.

The optional goal-wrist path uses the practice pack's published goal capture
arm pose. Real goal photos need a verified capture pose before using this path.
No simulator state, task id, or seed is consumed by the detector.
"""
import cv2
import numpy as np

from kinematics import TABLE_Z, arm, on_plane, right_camera, rz
from vision import blobs, fixture
from registration import registered_target
from clipped_tray import clipped_target


def goal_wrist_camera(goal_arm_q=None):
    """Fixed *goal* camera in the public practice renderer, not current wrist."""
    q = (np.array([-.5729, -1.8367, 1.9775, -1.9350, -1.1251,
                   1.8863 - 7 * np.pi / 8]) if goal_arm_q is None else goal_arm_q)
    pos, palm, _ = arm(q)
    mount = palm @ rz(np.pi / 2)
    centre = pos + mount @ np.array([.014, .1103, .0649 - .1314])
    axes = mount @ np.array([[-1, 0, 0], [0, .92388, -.38268],
                            [0, .38268, .92388]])
    return centre, axes, 305.0


def _from_goal_wrist(image, goal_arm_q=None):
    # The tray/bolt can be occluded by the goal gripper. The opposite outer
    # edge of the tall block stays visible and has a known 230 mm length.
    mask = fixture(image).astype(np.uint8)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    contour = max(contours, key=cv2.contourArea)
    if cv2.contourArea(contour) < 500:
        return None
    polygon = cv2.approxPolyDP(contour, 3.0, True).reshape(-1, 2)
    points = on_plane(polygon, goal_wrist_camera(goal_arm_q), TABLE_Z + .115)[:, :2]
    candidates = []
    for a, b in zip(points, np.roll(points, -1, axis=0)):
        vector = b - a
        length = np.linalg.norm(vector)
        if not .215 < length < .245:
            continue
        if vector[0] < 0:
            vector = -vector
        heading = np.arctan2(vector[1], vector[0])
        # Public fixture yaw is -90 degrees +/-15. A small calibration margin
        # admits pixel quantisation; shorter tray-level edges fail the length
        # check when projected onto the tall block's plane.
        if abs(heading) > np.deg2rad(22):
            continue
        midpoint = (a + b) / 2
        inward = np.array([-np.sin(heading), np.cos(heading)])
        centre = midpoint + .1985 * inward  # block x=.125 -> tray x=-.0735
        candidates.append((midpoint[1], centre, heading))
    if not candidates:
        return None
    # The outer block edge lies on the robot-facing (lower-y) side. This
    # distinguishes it from the parallel edge next to the tray if both show.
    return min(candidates, key=lambda item: item[0])[1:]


def detect_tray(current, goal, camera=None, *, goal_wrist=None, goal_arm_q=None):
    """Return ``(centre_xy, long_axis_heading)`` or None from decoded BGR RGBs.

    Prefer ``goal_wrist`` on the practice renderer. Otherwise look for the
    newly placed grey bolt beside cyan in a fixed side view. That fallback
    must return None when the block hides the goal bolt (including seed 0).
    The side fallback uses approximate nominal calibration and object height.
    """
    if goal_wrist is not None:
        result = registered_target(goal_wrist, goal_arm_q, _from_goal_wrist, goal_wrist_camera)
        if result is not None:
            return result
    if current is None or goal is None:
        return None
    camera = right_camera() if camera is None else camera
    goal_i = goal.astype(np.int16)
    brightness = goal_i.mean(axis=2)
    changed = brightness - current.astype(np.int16).mean(axis=2)
    cyan = fixture(goal)
    near = cv2.distanceTransform((~cyan).astype(np.uint8), cv2.DIST_L2, 3) < 12
    mask = ((brightness > 116) & (np.ptp(goal_i, axis=2) < 46)
            & (changed > 24) & near & ~cyan)
    candidates = []
    for pixels in blobs(mask, 30):
        points = on_plane(pixels, camera, TABLE_Z + .04)[:, :2]
        centre = points.mean(axis=0)
        eigenvalues, axes = np.linalg.eigh(np.cov(points.T))
        length, width = np.sqrt(np.maximum(eigenvalues[::-1], 0)) * 3.46
        if .025 < length < .15 and .005 < width < .07 and length > 1.3 * width:
            axis = axes[:, -1]
            candidates.append((len(pixels), centre, np.arctan2(axis[1], axis[0])))
    if candidates:
        return max(candidates, key=lambda item: item[0])[1:]
    if goal_wrist is not None:
        return clipped_target(goal_wrist, goal_arm_q, goal_wrist_camera)
    return None
