"""Observation-only optical perception using the frozen participant's public geometry."""

from __future__ import annotations

from functools import lru_cache

import cv2
import numpy as np
from fixture.perception import _fixture
from kinematics import TABLE_Z, rz, wrist_camera
from kit_choice import kit_models
from vision import decode, fixture

from .generic_skills import BOLTS, FLAT_PARTS
from .goal_assignment import SEATS, TRAY_CORNERS, register_support_views
from .perception import CLASSES

ROLES = ("wrist", "right", "left")
DIRECTIONS = np.array([[1, 0], [0, 1], [0.7071, 0.7071], [0.7071, -0.7071]])
ANCHORS = np.array(
    [
        [-0.026, -0.115, 0.115],
        [0.125, -0.115, 0.115],
        [0.125, 0.115, 0.115],
        [-0.026, 0.115, 0.115],
        *SEATS.values(),
        *TRAY_CORNERS,
    ]
)


def _empty():
    return {"detections": [], "fixture_keypoints": None, "camera_from_fixture": None}


@lru_cache(maxsize=1)
def _models():
    rows = []
    for kind, size, outlines, _ in kit_models():
        name = next(n for n in CLASSES if n.split("x")[0] == f"{kind}_m{size}")
        rows.append((name, outlines))
        if name == "bolt_m16x50":
            rows.append(
                ("bolt_m30x100", outlines * (BOLTS["bolt_m30x100"][0] / BOLTS[name][0]))
            )
        if name == "washer_m33":
            for small, (height, radius, _) in FLAT_PARTS.items():
                if small.startswith("washer_") and small != name:
                    rows.append(
                        (
                            small,
                            outlines * [radius / 0.030, radius / 0.030, height / 0.005],
                        )
                    )
    return rows


def _ray(uv, cam):
    r = cam["rotation"]
    ray = r.T @ np.r_[(uv - [319.5, 179.5]) / cam["focal"], 1.0]
    return -r.T @ cam["translation"], ray / np.linalg.norm(ray)


def _point(first, second):
    a, u = first
    b, v = second
    cross = u @ v
    if 1 - cross**2 < 0.1:
        return None
    delta = b - a
    s = (delta @ u - cross * (delta @ v)) / (1 - cross**2)
    t = s * cross - delta @ v
    p, q = a + s * u, b + t * v
    if min(s, t) < 0 or np.linalg.norm(p - q) > 0.009:
        return None
    xyz = (p + q) / 2
    if abs(xyz[0]) > 0.55 or abs(xyz[1]) > 0.55 or not -0.012 < xyz[2] < 0.23:
        return None
    return xyz


def _pixels(image, cam, reference=None):
    rows = []
    bgr = image.astype(np.int16)
    bright = bgr.mean(2)
    gray = np.ptp(bgr, axis=2) < 44
    sources = [gray & (bright > 120)]
    if reference is not None:
        # Positive RGB differences can isolate a fastener against bright clutter.
        delta = (bgr - reference.astype(np.int16)).mean(2)
        sources.insert(0, gray & (bright > 75) & (delta > 14))
    for mask in sources:
        count, labels, stats, centers = cv2.connectedComponentsWithStats(
            mask.astype(np.uint8)
        )
        for index in range(1, count):
            x, y, w, h, area = stats[index].tolist()
            if not (35 <= area <= 7500 and 5 <= w <= 145 and 5 <= h <= 145):
                continue
            if min(x, y, 640 - x - w, 360 - y - h) <= 4:
                continue
            part = labels[y : y + h, x : x + w] == index
            ys, xs = np.nonzero(part)
            pixels = np.column_stack((xs + x, ys + y))
            spans = np.ptp(np.einsum("ij,kj->ik", pixels, DIRECTIONS), axis=0)
            rows.append((_ray(centers[index], cam), spans, (x, y, w, h), part))
    return rows


def _project_fixture(points, cam):
    xyz = points @ cam["rotation"].T + cam["translation"]
    return xyz[..., :2] * cam["focal"] / xyz[..., 2:] + [319.5, 179.5]


def _classify(xyz, observations):
    ranked = []
    for name, outlines in _models():
        # Both cameras must support the same object orientation and dimensions.
        score = 0
        for measured, cam in observations:
            projected = _project_fixture(outlines + xyz, cam)
            spans = np.ptp(projected @ DIRECTIONS.T, axis=1)
            score += (
                np.mean(np.abs(spans - measured) / np.maximum(4.0, measured), axis=1)
                / 2
            )
        ranked.append((float(score.min()), name))
    ranked.sort()
    error, name = ranked[0]
    if error > 0.18 or ranked[1][0] - error < 0.035:
        return None
    return name, 1 - error


def _parts(images, views, references):
    roles = ("wrist", "right")
    cams = [views[r]["camera_from_fixture"] for r in roles]
    if any(c is None for c in cams):
        return
    wrist, side = [
        _pixels(images[r], c, references.get(r)) for r, c in zip(roles, cams)
    ]
    paired = []
    for i, a in enumerate(wrist):
        for j, b in enumerate(side):
            xyz = _point(a[0], b[0])
            if xyz is None:
                continue
            # Fasteners rest on the table, tray, fixture, or another fastener.
            if xyz[2] > 0.09 and not (-0.16 < xyz[0] < 0.16 and abs(xyz[1]) < 0.15):
                continue
            result = _classify(xyz, [(a[1], cams[0]), (b[1], cams[1])])
            if result:
                paired.append((i, j, *result, xyz))
    selected = []
    for i, j, name, conf, xyz in sorted(paired, key=lambda p: -p[3]):
        if any(np.linalg.norm(xyz - other[4]) < 0.025 for other in selected):
            continue
        if any(
            (oi == i or oj == j)
            and np.linalg.norm(pos - xyz) >= 0.025
            or other_name != name
            and np.linalg.norm(pos - xyz) < 0.025
            and abs(conf - other_conf) < 0.045
            for oi, oj, other_name, other_conf, pos in paired
        ):
            continue
        if max(wrist[i][1][:2]) < 13 and max(side[j][1][:2]) < 13:
            continue
        selected.append((i, j, name, conf, xyz))
        for role, (_, _, (x, y, w, h), pixels) in zip(roles, [wrist[i], side[j]]):
            mask = np.zeros((360, 640), bool)
            mask[y : y + h, x : x + w] = pixels
            views[role]["detections"].append(
                {
                    "class_name": name,
                    "class_id": CLASSES.index(name),
                    "confidence": conf,
                    "mask": mask,
                    "box_xyxy": np.array([x, y, x + w, y + h]),
                }
            )


@lru_cache(maxsize=1)
def _seat_outlines():
    shapes = []
    for i, diameter in enumerate((0.020, 0.028, 0.035, 0.041, 0.051, 0.060)):
        hexagon = i >= 3
        if hexagon:
            theta = np.arange(6) * np.pi / 3
            corners = np.column_stack((np.cos(theta), np.sin(theta))) / np.cos(
                np.pi / 6
            )
            circle = np.concatenate(
                [
                    a + (b - a) * np.linspace(0, 1, 8, endpoint=False)[:, None]
                    for a, b in zip(corners, np.roll(corners, -1, axis=0))
                ]
            )
        else:
            theta = np.arange(48) * np.pi / 24
            circle = np.column_stack((np.cos(theta), np.sin(theta)))
        mouth = 0.004 if hexagon else 0.008
        profiles = []
        for radius, z in ((diameter / 2 + mouth, 0), (diameter / 2, -mouth)):
            profiles.append(
                ANCHORS[4 + i]
                + np.column_stack((radius * circle, np.full(len(circle), z)))
            )
        shapes.append(profiles)
    return shapes


def _seat_center(i, uv, cam, distance, cyan):
    # Fit the measured chamfer edge to the projected hole or hex aperture.
    # Require support along the rim and reject a match to an unrelated line.
    for profile in _seat_outlines()[i - 4]:
        outline = np.rint(_project_fixture(profile, cam)).astype(int)
        if np.any(outline.min(0) < 4) or np.any(outline.max(0) > [635, 355]):
            continue
        if min(np.ptp(outline, axis=0)) < 4:
            continue
        offsets = np.array([(x, y) for x in range(-3, 4) for y in range(-3, 4)])
        pts = outline[None] + offsets[:, None]
        u, v = pts[:, :, 0], pts[:, :, 1]
        err = distance[v, u]
        match = np.mean(err < 1.5, axis=1)
        scores = np.mean(np.minimum(err, 5), axis=1) + 0.06 * np.linalg.norm(
            offsets, axis=1
        )
        idx = scores.argmin()
        if (
            match[idx] >= 0.72
            and np.mean(cyan[v[idx], u[idx]]) >= 0.70
            and np.max(np.mean(err[idx].reshape(4, -1), axis=1)) < 2.9
        ):
            return uv + offsets[idx]
    return None


def _landmarks(image, cam):
    # Anchor projections only nominate patches. Corners and closed seat outlines
    # must each have independent local image evidence to receive confidence.
    projected = _project_fixture(ANCHORS, cam)
    points = np.zeros((14, 3))
    cyan = fixture(image)
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, 18, 42)
    distance = cv2.distanceTransform((edges == 0).astype(np.uint8), cv2.DIST_L2, 3)
    for i, uv in enumerate(projected):
        if not np.isfinite(uv).all() or not (10 <= uv[0] < 630 and 10 <= uv[1] < 350):
            continue
        x, y = np.rint(uv).astype(int)
        if cyan[y - 8 : y + 9, x - 8 : x + 9].mean() < 0.20:
            continue
        if 4 <= i < 10:
            center = _seat_center(i, uv, cam, distance, cyan)
            if center is not None:
                points[i] = [*center, 0.9]
                continue
            contours, _ = cv2.findContours(
                edges[
                    y - 22 if y >= 22 else 0 : min(360, y + 23),
                    max(0, x - 22) : min(640, x + 23),
                ],
                cv2.RETR_LIST,
                cv2.CHAIN_APPROX_SIMPLE,
            )
            centers = []
            for contour in contours:
                _bx, _by, w, h = cv2.boundingRect(contour)
                area = cv2.contourArea(contour)
                if not (4 <= w <= 39 and 3 <= h <= 39 and area > 0.42 * w * h):
                    continue
                m = cv2.moments(contour)
                center = np.array([m["m10"], m["m01"]]) / m["m00"] + [
                    max(0, x - 22),
                    max(0, y - 22),
                ]
                if np.linalg.norm(center - uv) <= 5:
                    centers.append(center)
            if centers:
                points[i] = [*min(centers, key=lambda p: np.linalg.norm(p - uv)), 0.85]
        else:
            corners = cv2.goodFeaturesToTrack(
                gray[y - 8 : y + 9, x - 8 : x + 9], 6, 0.12, 3
            )
            if corners is not None:
                coords = corners[:, 0] + [x - 8, y - 8]
                best = coords[np.linalg.norm(coords - uv, axis=1).argmin()]
                if np.linalg.norm(best - uv) <= 5:
                    points[i] = [*best, 0.80]
    return points


class OpticalPerception:
    """Call set_observation with the current wire images, goal images and proprio."""

    revision = "optical-stereo-outline-v2"

    def __init__(self):
        self.goal_wire = None
        self.goal_images = {}
        self.images = {}
        self.goals = {}
        self.current = {}
        self.base = None

    def warmup(self):
        _models()

    def set_observation(self, obs):
        goal = obs["goal"]
        new_goal = self.goal_wire != (goal["wrist"], goal["right"], goal["left"])
        if new_goal:
            self.goal_wire = (goal["wrist"], goal["right"], goal["left"])
            self.goal_images = {r: decode(goal[r]) for r in ROLES}
            self.goals = {r: _empty() for r in ROLES}
            registered = register_support_views(
                self.goal_images, self.goals, self.goal_images, self.goals
            )
            self.base = None
            if registered is not None:
                _, self.goals = registered
                origin, yaw = _fixture(goal["wrist"])
                self.base = (rz(yaw), np.r_[origin, TABLE_Z])
                self._measure(
                    self.goal_images,
                    self.goals,
                    {r: decode(obs["images"][r]) for r in ROLES},
                )
        self.images = {r: decode(obs["images"][r]) for r in ROLES}
        self.current = {r: _empty() for r in ROLES}
        if self.base is None:
            return
        self.current["right"]["camera_from_fixture"] = self.goals["right"][
            "camera_from_fixture"
        ]
        wrist = self.goals["wrist"]["camera_from_fixture"]
        if obs.get("proprio") is not None:
            eye, axes, focal = wrist_camera(obs["proprio"])
            r = np.diag([1, -1, 1]) @ axes.T
            rotation, origin = self.base
            self.current["wrist"]["camera_from_fixture"] = dict(
                wrist,
                rotation=r @ rotation,
                translation=r @ (origin - eye),
                focal=focal,
            )
        else:
            # Reset-image tests lack proprio. Use the goal camera only if the
            # unchanged visible fixture silhouette confirms the same wrist pose.
            a, b = fixture(self.images["wrist"]), fixture(self.goal_images["wrist"])
            if np.count_nonzero(a & b) / max(1, np.count_nonzero(a | b)) >= 0.90:
                self.current["wrist"]["camera_from_fixture"] = wrist
        self._measure(self.images, self.current, self.goal_images)
        if new_goal:
            # A seated or inserted part can expose only its head. A template
            # match to that truncated outline is ambiguous without corroboration
            # of that part size in the two current camera views.
            observed = {d["class_name"] for d in self.current["wrist"]["detections"]}
            for view in self.goals.values():
                view["detections"] = [
                    d for d in view["detections"] if d["class_name"] in observed
                ]

    @staticmethod
    def _measure(images, views, references):
        for role in ROLES:
            cam = views[role]["camera_from_fixture"]
            if cam is not None:
                views[role]["fixture_keypoints"] = _landmarks(images[role], cam)
        # Goal and live tripods share pixel coordinates. A wrist can move
        # between exposures. Only subtract registered wrist frames.
        if "wrist" in references:
            a, b = fixture(images["wrist"]), fixture(references["wrist"])
            if np.count_nonzero(a & b) / max(1, np.count_nonzero(a | b)) < 0.87:
                references = {k: v for k, v in references.items() if k != "wrist"}
        _parts(images, views, references)

    def predict(self, bgr, role, *, pose=True):
        if role not in ROLES or bgr.shape != (360, 640, 3) or bgr.dtype != np.uint8:
            raise ValueError("Expected a 640x360 uint8 BGR contestant camera image")
        for pixels, views in (
            (self.images, self.current),
            (self.goal_images, self.goals),
        ):
            if role in pixels and np.array_equal(pixels[role], bgr):
                row = views[role]
                return (
                    row
                    if pose
                    else dict(row, fixture_keypoints=None, camera_from_fixture=None)
                )
        return _empty()
