"""Localize bolts and washers from contestant side and wrist RGB views."""
import base64

import cv2
import numpy as np

from kinematics import TABLE_Z, on_plane, right_camera, wrist_camera

BOLT_PLANE = TABLE_Z + .014


def decode(encoded):
    return cv2.imdecode(np.frombuffer(base64.b64decode(encoded), np.uint8), cv2.IMREAD_COLOR)


def fixture(image):
    b, g, r = cv2.split(image.astype(np.int16))
    return (b > r + 35) & (g > r + 28)


def blobs(mask, min_size):
    mask = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
    for i in range(1, count):
        if min_size <= stats[i, cv2.CC_STAT_AREA] <= 4500:
            # Only materialise the relevant bounding box.
            x, y, w, h = stats[i, :4]
            v, u = np.where(labels[y:y+h, x:x+w] == i)
            yield np.column_stack([u + x, v + y])


def side_target(current, goal):
    change = current.astype(float).mean(2) - goal.astype(float).mean(2)
    neutral = np.ptp(current.astype(np.int16), axis=2) < 55
    # Ignore arm/background motion far from the observed fixture.
    near = cv2.distanceTransform((~fixture(goal)).astype(np.uint8), cv2.DIST_L2, 3) < 210
    mask = (change > 26) & neutral & near & ~fixture(goal)
    candidates = list(blobs(mask, 32))
    if not candidates:
        return None
    pixels = max(candidates, key=len)
    return on_plane(pixels.mean(axis=0), right_camera(), BOLT_PLANE)[0, :2]


def wrist_target(image, proprio, prior):
    camera = wrist_camera(proprio)
    # Bolt metal appears grey-white against the table. The side-camera prior
    # rejects the finger pads, room and reflections in this view.
    rgb = image.astype(np.int16)
    mask = (rgb.mean(2) > 116) & (np.ptp(rgb, axis=2) < 46)
    candidates = []
    for pixels in blobs(mask, 25):
        xyz = on_plane(pixels, camera, BOLT_PLANE)[:, :2]
        centre = xyz.mean(axis=0)
        dist = np.linalg.norm(centre - prior)
        if dist > .085:
            continue
        vals, axes = np.linalg.eigh(np.cov(xyz.T))
        length, width = np.sqrt(vals[::-1]) * 3.46
        if .018 < length < .135 and .003 < width < .045 and length > width * 1.3:
            axis = axes[:, -1]
            heading = np.arctan2(axis[1], axis[0])
            candidates.append((dist, centre, heading))
    if candidates:
        return min(candidates, key=lambda candidate: candidate[0])[1:]
    return None


def wrist_washer(image, proprio, prior):
    """Locate the broad, nearly circular M33 washer from live wrist RGB."""
    camera = wrist_camera(proprio)
    rgb = image.astype(np.int16)
    mask = (rgb.mean(2) > 116) & (np.ptp(rgb, axis=2) < 46)
    candidates = []
    for pixels in blobs(mask, 25):
        xy = on_plane(pixels, camera, TABLE_Z + .005)[:, :2]
        centre = xy.mean(axis=0)
        distance = 0. if prior is None else np.linalg.norm(centre - prior)
        if distance > .085 or not (.3 < centre[0] < .95 and -.6 < centre[1] < .3):
            continue
        values = np.linalg.eigvalsh(np.cov(xy.T))
        length, width = np.sqrt(np.maximum(values[::-1], 0)) * 3.46
        # The M33 washer's 60 mm outer diameter separates it from the smaller
        # clutter nuts. Orientation around its normal is irrelevant to grasp.
        if .047 < length < .080 and .043 < width < .075 and length < 1.3 * width:
            candidates.append((distance + abs(length - .06) + abs(width - .06), centre))
    return min(candidates, key=lambda item: item[0])[1] if candidates else None
