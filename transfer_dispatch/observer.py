"""Check image geometry and support evidence before actuating the relocation controller."""
import base64

import cv2
import numpy as np

from .constraints.vision import HUES, keypoints, pixel_at, side_cameras, wrist_camera
from kinematics import on_plane
from .goals import Relation

ROLES = ("wrist", "left", "right")
HEIGHT_CHANGE = {
    Relation.IN_BIN: (-.026, .033),
    Relation.ON_PLATFORM: (.016, .083),
    Relation.ON_BLOCK: (.035, .116),
}


def decode_views(views):
    images = {}
    for role in ROLES:
        raw = base64.b64decode(views[role], validate=True)
        if not raw:
            raise ValueError("empty JPEG")
        image = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
        if image is None or image.shape != (360, 640, 3):
            raise ValueError("expected three 640 by 360 RGB photographs")
        images[role] = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    return images



def colour_mask(image, colour):
    hue, sat, value = cv2.split(cv2.cvtColor(image, cv2.COLOR_RGB2HSV))
    if colour == "white":
        return (sat < 45) & (value > 165), value
    centre = 91 if colour == "teal" else HUES[colour]
    distance = np.abs(hue.astype(int) - centre)
    return (np.minimum(distance, 180 - distance) <= 13) & (sat > 65) & (value > 50), value


def source_shape(obs, goal, source):
    image = obs["images"]["wrist"]
    camera = wrist_camera(obs["proprio"])
    uv = tuple(pixel_at(source, camera, image.shape))
    mask, brightness = colour_mask(image, goal.colour)
    mask &= cv2.absdiff(image, obs["goal"]["wrist"]).max(axis=2) > 22
    contours, _ = cv2.findContours(mask.astype("uint8"), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for contour in contours:
        if cv2.contourArea(contour) < 30 or cv2.pointPolygonTest(contour, uv, True) < -4:
            continue
        region = np.zeros(mask.shape, "uint8")
        cv2.drawContours(region, [contour], -1, 1, -1)
        top = (region > 0) & (brightness >= np.percentile(brightness[region > 0], 85) - 10)
        tops, _ = cv2.findContours(top.astype("uint8"), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not tops:
            continue
        points = max(tops, key=cv2.contourArea)[:, 0]
        metric = on_plane(points, camera, source[2])[:, :2].astype("float32")
        short, long = sorted(cv2.minAreaRect(metric)[1])
        if short <= .015 or long <= .02:
            continue
        fill = cv2.contourArea(metric) / (short * long)
        ratio = short / long
        if goal.shape == "brick":
            return .027 < short < .052 and .052 < long < .085 and ratio < .78 and fill >= .82
        if goal.shape == "puck":
            return .038 < long < .065 and ratio > .80 and .64 < fill < .83
        return .033 < short <= long < .058 and ratio > .78 and fill >= .83
    return False


def support_seen(image, name, destination, camera):
    uv = pixel_at(destination, camera, image.shape)
    if not np.isfinite(uv).all():
        return False
    u, v = np.rint(uv).astype(int)
    if not (0 <= u < image.shape[1] and 0 <= v < image.shape[0]):
        return False
    # The current frame shows the empty destination before the part is transported.
    roi = image[max(0,v-19):v+20, max(0,u-19):u+20]
    mask, _ = colour_mask(roi, name)
    return np.count_nonzero(mask) >= 25


def inspect(obs, goal):
    # The controller triangulates a goal from the reset wrist pose. Reject
    # a substantially moved camera before treating pixel change as part motion.
    for role in ROLES:
        dif = cv2.absdiff(obs["images"][role], obs["goal"][role]).max(axis=2)
        if (dif < 24).mean() < .84:
            return "unaligned_images"
    pair = keypoints(obs, goal.colour)
    if pair is None:
        return "colour_landmarks_unresolved"
    source, destination = pair
    if not np.isfinite(pair).all():
        return "nonfinite_landmarks"
    if any(not (.36 < p[0] < .90 and -.50 < p[1] < .28) for p in pair):
        return "outside_calibrated_workspace"
    if not .075 <= np.linalg.norm(destination[:2] - source[:2]) <= .53:
        return "ambiguous_displacement"
    if not source_shape(obs, goal, source):
        return "source_shape_mismatch"
    lower, upper = HEIGHT_CHANGE[goal.relation]
    if not lower <= destination[2] - source[2] <= upper:
        return "support_height_mismatch"
    left, right = side_cameras()
    cams = {"wrist": wrist_camera(obs["proprio"]), "left": left, "right": right}
    matches = [support_seen(obs["images"][role], goal.support_colour, destination, cams[role]) for role in ROLES]
    return None if sum(matches) >= 2 else "support_colour_unresolved"
