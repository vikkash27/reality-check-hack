"""Estimate the moved part's initial and requested top-face keypoints from public RGB."""

import re

import cv2
import numpy as np

from evaluation.challengers.vision_ik.kinematics import TABLE_Z, right_camera, wrist_camera

# OpenCV HSV hue in half-degrees. These broad bands describe everyday colour names.
HUES = {"red": 0, "yellow": 26, "green": 67, "blue": 109, "violet": 143, "white": None}
LEFT_X = np.array([-0.57209, 0.82018, -0.00376])
LEFT_Y = np.array([-0.09034, -0.05846, 0.99419])


def side_cameras():
    right = right_camera()
    left = (
        np.array([1.0258, 0.3027, 0.0043]),
        np.column_stack([LEFT_X, LEFT_Y, -np.cross(LEFT_X, LEFT_Y)]),
        right[2],
    )
    return left, right


def requested_colour(instruction):
    return next((word for word in re.findall(r"[a-z]+", instruction.lower()) if word in HUES), None)


def face(image, colour, changed=None, near=None):
    """Return top-face pixel centre, excluding shadows and unchanged scene distractors."""
    hsv = cv2.cvtColor(image, cv2.COLOR_RGB2HSV)
    hue, sat, value = cv2.split(hsv)
    if colour == "white":
        mask = (sat < 45) & (value > 165)
    else:
        distance = np.abs(hue.astype(int) - HUES[colour])
        mask = (np.minimum(distance, 180 - distance) <= 13) & (sat > 70) & (value > 55)
    if changed is not None:
        mask &= changed
    count, labels, stats, centres = cv2.connectedComponentsWithStats(mask.astype("uint8"))
    candidates = [i for i in range(1, count) if stats[i, cv2.CC_STAT_AREA] >= 12]
    if near is not None:
        candidates = [
            i for i in candidates if np.linalg.norm(centres[i] - near) < image.shape[0] * 0.25
        ]
    if not candidates:
        return None
    i = (
        max(candidates, key=lambda i: stats[i, cv2.CC_STAT_AREA])
        if near is None
        else min(candidates, key=lambda i: np.linalg.norm(centres[i] - near))
    )
    region = labels == i
    # Top faces receive the most illumination in the tabletop scene.
    threshold = np.percentile(value[region], 85) - 10
    y, x = np.where(region & (value >= threshold))
    pixels = np.column_stack([x, y])
    return np.median(pixels, axis=0)


def ray(pixel, camera, shape):
    eye, basis, focal = camera
    height, width = shape[:2]
    f = focal * height / 360
    x, y = pixel
    direction = basis @ np.array([(x - (width - 1) / 2) / f, ((height - 1) / 2 - y) / f, 1.0])
    return eye, direction / np.linalg.norm(direction)


def intersect(line, height):
    eye, direction = line
    return eye + (height - eye[2]) / direction[2] * direction


def pixel_at(point, camera, shape):
    eye, basis, focal = camera
    x, y, z = basis.T @ (point - eye)
    h, w = shape[:2]
    return np.array([(w - 1) / 2 + focal * h / 360 * x / z, (h - 1) / 2 - focal * h / 360 * y / z])


def keypoints(obs, colour):
    """Goal and current wrist have the same camera pose at reset in team TransferWorld."""
    left, right = side_cameras()
    cameras = {"wrist": wrist_camera(obs["proprio"]), "right": right, "left": left}
    lines = {"images": {}, "goal": {}}
    for view, camera in cameras.items():
        current, goal = obs["images"][view], obs["goal"][view]
        diff = np.max(cv2.absdiff(current, goal), axis=2) > 22
        for key, img in (("images", current), ("goal", goal)):
            found = face(img, colour, changed=diff)
            if found is not None:
                lines[key][view] = ray(found, camera, img.shape)
    points = []
    for bearings in lines.values():
        if "wrist" not in bearings or len(bearings) < 2:
            return None
        normals = [np.eye(3) - np.outer(d, d) for _, d in bearings.values()]
        point = np.linalg.lstsq(
            sum(normals), sum(m @ e for m, (e, _) in zip(normals, bearings.values())), rcond=None
        )[0]
        if not TABLE_Z + 0.008 < point[2] < TABLE_Z + 0.18:
            return None
        points.append(intersect(bearings["wrist"], point[2]))
    return points


def refine(obs, colour, prior):
    img = obs["images"]["wrist"]
    camera = wrist_camera(obs["proprio"])
    found = face(img, colour, near=pixel_at(prior, camera, img.shape))
    if found is None:
        return None
    point = intersect(ray(found, camera, img.shape), prior[2])
    return point if np.linalg.norm(point - prior) < 0.035 else None


def side_displacement(obs, colour, current_prior, goal_prior):
    """Relative live-to-goal translation; side camera offset largely cancels across images."""
    left, right = side_cameras()
    positions = []
    for key, prior in (("images", current_prior), ("goal", goal_prior)):
        matrices, rhs = [], []
        for name, camera in (("right", right), ("left", left)):
            img = obs[key][name]
            uv = pixel_at(prior, camera, img.shape)
            found = face(img, colour, near=uv)
            if found is None:
                return None
            eye, axis = ray(found, camera, img.shape)
            projector = np.eye(3) - np.outer(axis, axis)
            matrices.append(projector)
            rhs.append(projector @ eye)
        positions.append(np.linalg.solve(sum(matrices), sum(rhs)))
    return positions[1] - positions[0]
