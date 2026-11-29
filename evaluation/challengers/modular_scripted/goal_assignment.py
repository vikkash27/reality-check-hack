"""Resolve observed changes between registered current and goal part silhouettes.

All coordinates are metres in the fixed fixture frame. Static fixture dimensions
are from the published fixture_v3.json. No scene calibration or poses are read.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, replace

import cv2
import numpy as np

from .perception import CLASSES

# Target xyz denotes the mouth centre for a bore/pocket and the floor for a tray.
SEATS = {
    "bore_m16": (0.0072, 0.0035, 0.115),
    "bore_m24": (0.0072, 0.0860, 0.115),
    "bore_m30": (0.0072, -0.0825, 0.115),
    "hex_m24": (0.07735, -0.0825, 0.115),
    "hex_m30": (0.07735, 0.0775, 0.115),
    "hex_m36": (0.07735, -0.0050, 0.115),
}
TRAY_CENTER = np.array([-0.0735, 0.0])
PART_PATTERN = re.compile(r"\b(bolt|washer|nut)\b")
SIZE = {name: int(re.search(r"_m(\d+)", name)[1]) for name in CLASSES[:-1]}


@dataclass(frozen=True)
class Assignment:
    source_class: str
    source_xyz: tuple[float, float, float]
    seat_name: str
    target_xyz: tuple[float, float, float]
    target_pose: str
    confidence: float
    order: int
    support_class: str | None = None
    evidence: str = "goal_images"
    instruction_clause: str = ""


@dataclass
class Part:
    xyz: np.ndarray
    confidence: float
    views: list
    support_base: tuple[float, float, float] | None = None


def _ambiguous_classes(views):
    """Keep duplicate-instance evidence distinct from an absent observation."""
    ambiguous = set()
    for role in ("left", "right", "wrist"):
        view = views.get(role, {})
        if view.get("camera_from_fixture") is None:
            continue
        seen = set()
        for det in view.get("detections", ()):
            name = det["class_name"]
            if name not in SIZE or not 0.35 <= det["confidence"] <= 1.0:
                continue
            mask = np.asarray(det["mask"], dtype=np.uint8)
            if np.count_nonzero(mask) < 12:
                continue
            if name in seen:
                ambiguous.add(name)
            seen.add(name)
    return ambiguous


def _localize(views):
    """Triangulate mask centres using registered, distinct camera roles."""
    observations = {}
    ambiguous = set()
    for role in ("left", "right", "wrist"):
        view = views.get(role, {})
        camera = view.get("camera_from_fixture")
        if camera is None:
            continue
        rotation = np.asarray(camera["rotation"])
        eye = -rotation.T @ np.asarray(camera["translation"])
        seen = set()
        for det in view["detections"]:
            name = det["class_name"]
            if name not in SIZE or not 0.35 <= det["confidence"] <= 1.0:
                continue
            mask = np.asarray(det["mask"], dtype=np.uint8)
            moments = cv2.moments(mask, binaryImage=True)
            if moments["m00"] < 12:
                continue
            if name in seen:
                ambiguous.add(name)
            seen.add(name)
            uv = np.array([moments["m10"], moments["m01"]]) / moments["m00"]
            ray = rotation.T @ np.r_[(uv - [319.5, 179.5]) / camera["focal"], 1.0]
            ray /= np.linalg.norm(ray)
            observations.setdefault(name, []).append(
                (eye, ray, det["confidence"], camera, mask)
            )
    result = {}
    for name, rows in observations.items():
        if name in ambiguous or len(rows) < 2:
            continue
        part = _triangulate(rows)
        if part is not None:
            result[name] = part
    for view in views.values():
        support = view.get("observed_support")
        if support is not None and support.class_name in result:
            part = result[support.class_name]
            if np.linalg.norm(part.xyz[:2] - support.base_xyz[:2]) <= 0.025:
                part.support_base = support.base_xyz
                part.xyz[:] = support.base_xyz
                part.xyz[2] += 0.5 * (
                    HEAD_HEIGHT[SIZE[support.class_name]]
                    + int(support.class_name.split("x")[1]) / 1000
                )
                part.confidence = max(part.confidence, support.confidence)
    return result


def _fit_rays(rows):
    projectors = np.array([np.eye(3) - np.outer(ray, ray) for _, ray, *_ in rows])
    weights = np.array([r[2] for r in rows])
    normal = np.einsum("n,nij->ij", weights, projectors)
    if np.linalg.eigvalsh(normal)[0] < 0.04 * weights.sum():
        return None
    eyes = np.array([r[0] for r in rows])
    xyz = np.linalg.solve(normal, np.einsum("n,nij,nj->i", weights, projectors, eyes))
    errors = np.linalg.norm(np.einsum("nij,nj->ni", projectors, xyz - eyes), axis=1)
    if not np.isfinite(xyz).all() or any(
        np.dot(xyz - eye, ray) <= 0 for eye, ray, *_ in rows
    ):
        return None
    return xyz, errors


def _triangulate(rows):
    fit = _fit_rays(rows)
    if fit is None:
        return None
    xyz, errors = fit
    penalty = 1.0
    if errors.max() > 0.023:
        if len(rows) != 3:
            return None
        # A partly hidden shaft can shift one centroid by several centimetres.
        # Ignore that camera only when its visible area is unusually small
        # after accounting for camera depth, and the other two rays agree.
        areas = []
        for _, _, _, camera, mask in rows:
            depth = (camera["rotation"] @ xyz + camera["translation"])[2]
            areas.append(np.count_nonzero(mask) * (depth / camera["focal"]) ** 2)
        smallest, middle, _ = np.argsort(areas)
        if areas[smallest] >= 0.45 * areas[middle]:
            return None
        rows = [r for i, r in enumerate(rows) if i != smallest]
        fit = _fit_rays(rows)
        if fit is None or fit[1].max() > 0.006:
            return None
        xyz, errors = fit
        penalty = 0.85
    confidence = (
        penalty * np.mean([r[2] for r in rows]) * np.exp(-errors.mean() / 0.045)
    )
    return Part(xyz, float(confidence), rows)


def _standing_supported(goal, length):
    """Look for the tip high above the tray floor in a non-overhead silhouette."""
    if goal.support_base is not None:
        return True
    xyz = goal.xyz.copy()
    xyz[2] = 0.004 + length
    for _, _, _, camera, mask in goal.views:
        rotation = np.asarray(camera["rotation"])
        if abs(rotation[2, 2]) > 0.85:
            continue
        point = rotation @ xyz + camera["translation"]
        if point[2] <= 0:
            continue
        u, v = np.rint(camera["focal"] * point[:2] / point[2] + [319.5, 179.5]).astype(
            int
        )
        if 2 <= u < 638 and 2 <= v < 358 and mask[v - 2 : v + 3, u - 2 : u + 3].any():
            return True
    return False


def _destination(source, goal, goals, clause):
    xyz = goal.xyz
    family = source.split("_")[0]
    # Only consider the destination after the subject qualifier.
    clause = re.sub(r"\b(?:nearer|nearest|closest) (?:to )?(?:the )?tray\b", "", clause)
    if re.search(
        r"\b(shank|post|peg|stud)\b|(?:on|onto|over|around) (?:the |a )?(?:standing |upright )?(?:m\d+ )?bolt",
        clause,
    ):
        matches = [
            n
            for n, p in goals.items()
            if n.startswith("bolt_")
            and np.linalg.norm(p.xyz[:2] - xyz[:2]) < 0.017
            and abs(p.xyz[2] - xyz[2]) < 0.075
            and _standing_supported(p, int(n.split("x")[1]) / 1000)
        ]
        if family in ("washer", "nut") and len(matches) == 1:
            return "on:" + matches[0], tuple(xyz), "over_shank", matches[0]
        return None
    if re.search(r"\btray\b", clause):
        if not (
            -0.121 < xyz[0] < -0.026 and abs(xyz[1]) < 0.111 and -0.003 < xyz[2] < 0.09
        ):
            return None
        standing = "standing" in clause or "upright" in clause
        if standing and (
            family != "bolt"
            or not _standing_supported(goal, int(source.split("x")[1]) / 1000)
        ):
            return None
        return (
            "tray",
            (float(xyz[0]), float(xyz[1]), 0.004),
            "standing_on_head" if standing else "any",
            None,
        )
    if re.search(r"\b(hole|bore|pocket|recess)\b", clause):
        seat = min(SEATS, key=lambda n: np.linalg.norm(xyz[:2] - SEATS[n][:2]))
        distance = np.linalg.norm(xyz[:2] - SEATS[seat][:2])
        if distance > 0.025 or not 0.09 < xyz[2] < 0.15:
            return None
        if seat.startswith("hex") != bool(re.search(r"\b(pocket|recess)\b", clause)):
            return None
        size = re.search(r"\bm(\d+)\s+(?:hole|bore|pocket|recess)\b", clause)
        if size and not seat.endswith("m" + size[1]):
            return None
        if "largest" in clause and seat != (
            "hex_m36" if seat.startswith("hex") else "bore_m30"
        ):
            return None
        if (
            "match" in clause
            and family != "washer"
            and not seat.endswith("m" + str(SIZE[source]))
        ):
            return None
        support = None
        if re.search(r"(through|on top of|on) (?:the |a )?washer", clause):
            matches = [
                n
                for n, p in goals.items()
                if n.startswith("washer_")
                and np.linalg.norm(p.xyz[:2] - xyz[:2]) < 0.018
                and abs(p.xyz[2] - xyz[2]) < 0.035
            ]
            if family != "bolt" or len(matches) != 1:
                return None
            support = matches[0]
        return (
            seat,
            SEATS[seat],
            "flat_over_bore" if family == "washer" else "inserted",
            support,
        )
    return None


def _candidates(family, clause, current, observed):
    members = [n for n in observed if n.startswith(family + "_")]
    if family == "nut" and re.search(r"\b(pocket|recess)\b", clause):
        # Only classes with a compatible published hex seat can be subjects of
        # this destination. Small clutter nuts must not veto text fallback for
        # an observed pocket nut. All detections remain available to safety and
        # other tasks, including explicit small-nut requests for the tray.
        members = [n for n in members if f"hex_m{SIZE[n]}" in SEATS]
    explicit = re.search(
        r"\bm(\d+)(?:x\d+)?\s+" + family + r"\b|\b" + family + r"\s+m(\d+)", clause
    )
    if explicit:
        diameter = int(explicit[1] or explicit[2])
        return [n for n in members if SIZE[n] == diameter]
    if re.search(r"\b(smaller|smallest|larger|largest|bigger)\s+" + family, clause):
        if len(members) < 2:
            return []
        choose = min if re.search(r"\b(smaller|smallest)\s+" + family, clause) else max
        return [choose(members, key=SIZE.get)]
    if re.search(r"\b(nearer|nearest|closest)\b.*\btray\b", clause):
        if len(members) < 2 or any(n not in current for n in members):
            return []
        ranked = sorted(
            (np.linalg.norm(current[n].xyz[:2] - TRAY_CENTER), n) for n in members
        )
        return [ranked[0][1]] if ranked[1][0] - ranked[0][0] > 0.012 else []
    return members


def _visual_destination(name, goal, goals):
    """Classify the geometric relation even when the text only names the item."""
    poses = [
        _destination(name, goal, goals, phrase)
        for phrase in ("tray", "hole", "pocket", "over shank")
    ]
    poses = [p for p in poses if p is not None]
    return poses[0] if len(poses) == 1 else None


def _assignment(name, start, goal, dest, order):
    seat, xyz, pose, support = dest
    return Assignment(
        name,
        tuple(start.xyz),
        seat,
        xyz,
        pose,
        min(start.confidence, goal.confidence),
        order,
        support,
    )


# Published fastener dimensions (metres). Used for observed standing supports.
HEAD_HEIGHT = {16: 0.010, 24: 0.015, 30: 0.0187}
HEAD_WIDTH = {16: 0.024, 24: 0.036, 30: 0.046}
THICKNESS = {
    "nut_m12": 0.0108,
    "nut_m16": 0.0148,
    "nut_m20": 0.018,
    "nut_m24": 0.0215,
    "nut_m30": 0.0256,
    "nut_m36": 0.031,
    "washer_m12": 0.0025,
    "washer_m16": 0.003,
    "washer_m20": 0.003,
    "washer_m33": 0.005,
}
TRAY_CORNERS = [
    (-0.121, -0.111, 0.022),
    (-0.026, -0.111, 0.022),
    (-0.026, 0.111, 0.022),
    (-0.121, 0.111, 0.022),
]
METRIC = re.compile(r"\bm\s*(\d+)(?:\s*[x×]\s*(\d+))?\b")
TARGET_NOUN = (
    r"(?:hex\s+)?(?P<noun>bolt|washer|nut|bore|hole|pocket|recess|post|peg|stud|shank)"
)


@dataclass(frozen=True)
class StandingSupport:
    """Upright bolt axis in fixture metres, plus the actual agreeing masks."""

    class_name: str
    base_xyz: tuple[float, float, float]
    confidence: float
    masks: dict


def _support_pixels(view, image, *, rgb_components=False):
    cam = view.get("camera_from_fixture")
    if cam is None or image is None:
        return []
    # Bright neutral printed PLA against the practice table. A learned bolt
    # mask can still propose a dark or partly occluded observation.
    parts = []
    if rgb_components:
        bgr = image.astype(np.int16)
        neutral = (bgr.mean(2) > 90) & (np.ptp(bgr, axis=2) < 42)
        _, indices, stats, centers = cv2.connectedComponentsWithStats(
            neutral.astype(np.uint8)
        )
        for i, (x, y, w, h, area) in enumerate(stats[1:], 1):
            if not (15 <= area <= 5500 and 3 <= w <= 120 and 3 <= h <= 120):
                continue
            parts.append(
                (centers[i], (x, y, w, h), indices[y : y + h, x : x + w] == i, None)
            )
    for det in view["detections"]:
        if not det["class_name"].startswith("bolt_") or det["confidence"] < 0.5:
            continue
        mask = np.asarray(det["mask"], dtype=np.uint8)
        x, y, w, h = cv2.boundingRect(mask)
        if w < 3 or h < 3:
            continue
        ys, xs = np.nonzero(mask)
        parts.append(
            (
                np.array([xs.mean(), ys.mean()]),
                (x, y, w, h),
                mask[y : y + h, x : x + w].astype(bool),
                det["class_name"],
            )
        )
    return parts


def _project_support(points, cam):
    camera_points = points @ np.asarray(cam["rotation"]).T + cam["translation"]
    return (camera_points[:, :2] / camera_points[:, 2, None]) * cam["focal"] + [
        319.5,
        179.5,
    ]


def _support_template(center, name, cam):
    diameter = SIZE[name]
    height = HEAD_HEIGHT[diameter]
    length = int(name.split("x")[1]) / 1000
    angles = np.arange(16) * 2 * np.pi / 16
    circle = np.column_stack((np.cos(angles), np.sin(angles)))
    head = np.column_stack([circle * (HEAD_WIDTH[diameter] * 0.53), np.zeros(16)])
    shaft = np.column_stack([circle * (diameter * 0.0005), np.full(16, height)])
    points = (
        np.vstack([head, head + [0, 0, height], shaft, shaft + [0, 0, length]]) + center
    )
    uv = np.rint(_project_support(points, cam)).astype(np.int32)
    x, y = uv.min(0)
    w, h = uv.max(0) - [x, y] + 1
    if (
        x < 0
        or y < 0
        or x + w > 640
        or y + h > 360
        or not (3 <= w <= 150 and 3 <= h <= 150)
    ):
        return None
    uv -= np.array([x, y], dtype=np.int32)
    mask = np.zeros((h, w), np.uint8)
    for half in (uv[:32], uv[32:]):
        cv2.fillConvexPoly(mask, cv2.convexHull(half), 1)
    ys, xs = np.nonzero(mask)
    return np.array([x + xs.mean(), y + ys.mean()]), (x, y, w, h), mask.astype(bool)


def _mask_overlap(template, component, tolerance):
    # The offset accounts only for measured sub-frame calibration jitter.
    uv, (x, y, w, h), mask = template
    center, (a, b, c, d), actual, _ = component
    shift = np.rint(center - uv).astype(int)
    if np.linalg.norm(shift) > tolerance:
        return 0.0
    x += shift[0]
    y += shift[1]
    x0, y0 = max(x, a), max(y, b)
    x1, y1 = min(x + w, a + c), min(y + h, b + d)
    if x0 >= x1 or y0 >= y1:
        return 0.0
    intersect = np.count_nonzero(
        mask[y0 - y : y1 - y, x0 - x : x1 - x]
        & actual[y0 - b : y1 - b, x0 - a : x1 - a]
    )
    return intersect / (np.count_nonzero(mask) + np.count_nonzero(actual) - intersect)


def _visible_surface(xy):
    x, y = xy
    if abs(y) < 0.115 and -0.026 < x < 0.125:
        # A seated bolt's exposed head is not a standing support.
        return 0.115
    return 0.004 if abs(y) < 0.111 and -0.121 < x < -0.026 else 0.0


def observe_standing_support(images, views, *, rgb_components=False):
    """Fit the shank AND broad head in wrist and at least one side camera.

    images maps camera roles to uint8 BGR; views uses Perception.predict's
    schema. The known bolt dimensions are metric hypotheses. No support is
    inferred from a bare fixture landmark or from a task name.
    """
    from .perception import pixel_to_fixture

    cams = {
        k: v["camera_from_fixture"]
        for k, v in views.items()
        if v.get("camera_from_fixture") is not None and k in images
    }
    if "wrist" not in cams or len(cams) < 2:
        return None
    parts = {
        k: _support_pixels(views[k], images[k], rgb_components=rgb_components)
        for k in cams
    }
    wrist = cams["wrist"]
    hypotheses = []
    for candidate in parts["wrist"]:
        uv, _, _, tag = candidate
        for name in [tag] if tag else [n for n in SIZE if n.startswith("bolt_")]:
            diameter = SIZE[name]
            length = int(name.split("x")[1]) / 1000
            mid = 0.38 * (length + HEAD_HEIGHT[diameter])
            center = pixel_to_fixture(uv, wrist, mid)
            if center is None or np.linalg.norm(center[:2]) > 0.8:
                continue
            floor = _visible_surface(center[:2])
            center = pixel_to_fixture(uv, wrist, floor + mid)
            center[2] = floor
            tpl = _support_template(center, name, wrist)
            if tpl is None:
                continue
            # Align the predicted *shape centroid* with the observation; the
            # visible silhouette centroid need not lie on the support axis.
            corrected = pixel_to_fixture(uv + (uv - tpl[0]), wrist, floor + mid)
            center[:2] = corrected[:2]
            tpl = _support_template(center, name, wrist)
            score = _mask_overlap(tpl, candidate, 4) if tpl else 0.0
            if score < 0.60:
                continue
            used = {"wrist": candidate}
            side_scores = []
            for role, cam in cams.items():
                if role == "wrist" or abs(cam["rotation"][2, 2]) > 0.88:
                    continue
                tpl = _support_template(center, name, cam)
                if tpl is None:
                    continue
                best = (0.0, None)
                for part in parts[role]:
                    if part[3] and part[3] != name:
                        continue
                    value = _mask_overlap(tpl, part, 9)
                    if value > best[0]:
                        best = (value, part)
                if best[0] >= 0.60:
                    used[role] = best[1]
                    side_scores.append(best[0])
            if side_scores:
                quality = min(score, max(side_scores))
                hypotheses.append((quality, name, center.copy(), used))
    if not hypotheses:
        return None
    hypotheses.sort(key=lambda x: -x[0])
    quality, name, center, used = hypotheses[0]
    for rival, other, point, _ in hypotheses[1:]:
        if (
            other != name or np.linalg.norm(point[:2] - center[:2]) > 0.018
        ) and quality - rival < 0.09:
            return None
    masks = {}
    for role, (_, (x, y, w, h), part, _) in used.items():
        mask = np.zeros((360, 640), bool)
        mask[y : y + h, x : x + w] = part
        masks[role] = mask
    return StandingSupport(name, tuple(center), quality, masks)


def _attach_support(views, support):
    result = dict(views)
    for role, mask in support.masks.items():
        dets = views[role]["detections"]
        same = [
            d
            for d in dets
            if d["class_name"] == support.class_name and d["confidence"] >= 0.35
        ]
        if len(same) > 1:
            return None
        if (
            same
            and np.count_nonzero(mask & same[0]["mask"])
            / max(1, min(mask.sum(), same[0]["mask"].sum()))
            < 0.35
        ):
            return None
        if not same:
            for det in dets:
                if (
                    det["confidence"] >= 0.60
                    and np.count_nonzero(mask & det["mask"])
                    / max(1, np.count_nonzero(mask))
                    > 0.50
                ):
                    return None
            x, y, w, h = cv2.boundingRect(mask.astype(np.uint8))
            row = {
                "class_name": support.class_name,
                "class_id": CLASSES.index(support.class_name),
                "confidence": support.confidence,
                "mask": mask,
                "box_xyxy": np.array([x, y, x + w, y + h]),
            }
            dets = [*dets, row]
        result[role] = dict(views[role], detections=dets, observed_support=support)
    return result


def _goal_shank(images, views, support):
    """A ring can hide the head. Confirm exposed upper shank in real goal RGB."""
    name = support.class_name
    floor = np.array(support.base_xyz)
    diameter = SIZE[name]
    length = int(name.split("x")[1]) / 1000
    angles = np.arange(16) * 2 * np.pi / 16
    circle = np.column_stack((np.cos(angles), np.sin(angles))) * diameter * 0.0005
    head = HEAD_HEIGHT[diameter]
    outline = (
        np.vstack(
            [
                np.column_stack((circle, np.full(16, z)))
                for z in (head + 0.50 * length, head + length)
            ]
        )
        + floor
    )
    masks = {}
    for role, image in images.items():
        cam = views.get(role, {}).get("camera_from_fixture")
        if cam is None:
            continue
        uv = np.rint(_project_support(outline, cam)).astype(np.int32)
        roi = np.zeros(image.shape[:2], np.uint8)
        cv2.fillConvexPoly(roi, cv2.convexHull(uv), 1)
        # Registration can shift the projected outline slightly. Estimate
        # local contrast against the table/scene on either side of the shaft.
        if roi.sum() < 12:
            continue
        surrounding = cv2.dilate(roi, np.ones((13, 13), np.uint8)).astype(
            bool
        ) & ~roi.astype(bool)
        brightness = image.mean(2)
        neutral = (brightness > 90) & (np.ptp(image.astype(np.int16), axis=2) < 42)
        inside = roi.astype(bool)
        if not surrounding.any() or np.mean(neutral[inside]) < 0.59:
            continue
        if (
            np.median(brightness[inside]) - np.percentile(brightness[surrounding], 25)
            < 18
        ):
            continue
        masks[role] = inside & neutral
    if len(masks) < 2 or "wrist" not in masks:
        return None
    return StandingSupport(name, support.base_xyz, support.confidence, masks)


def register_support_views(
    current_images, current_views, goal_images, goal_views, proprio=None
):
    """Use measured fixture silhouettes if the keypoint head is unavailable.

    The frozen participant's wrist calibration and right optical registration
    are validated against visible masks, never against a reset or task ID.
    """
    import base64

    from fixture.perception import _fixture, _fixture_vertices, _project, _side_camera
    from kinematics import HOME, TABLE_Z, rz, wrist_camera
    from registration import _silhouette_fit
    from tray import goal_wrist_camera
    from vision import fixture

    def fixture_image(img, view):
        choices = [
            d
            for d in view.get("detections", ())
            if d["class_name"] == "fixture" and d["confidence"] >= 0.35
        ]
        if len(choices) > 1:
            return None
        if not choices:
            return img
        synthetic = np.zeros_like(img)
        synthetic[np.asarray(choices[0]["mask"], bool)] = [230, 230, 20]
        return synthetic

    def encoded(img):
        return base64.b64encode(cv2.imencode(".png", img)[1]).decode("ascii")

    if (
        not goal_images
        or not {"wrist", "right"}.issubset(goal_images)
        or "wrist" not in current_images
    ):
        return None
    g = fixture_image(goal_images["wrist"], goal_views.get("wrist", {}))
    r = fixture_image(goal_images["right"], goal_views.get("right", {}))
    c = fixture_image(current_images["wrist"], current_views.get("wrist", {}))
    if any(x is None for x in (g, r, c)):
        return None
    g_wire = encoded(g)
    fixture_pose = _fixture(g_wire)
    if fixture_pose is None:
        return None
    origin, yaw = fixture_pose
    rotation = rz(yaw)
    base = np.r_[origin, TABLE_Z]
    target = (origin + rotation[:2, :2] @ [-0.0735, 0.0], yaw + np.pi / 2)

    def fit(img, camera):
        contours, _ = cv2.findContours(
            fixture(img).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        return (
            _silhouette_fit(
                max(contours, key=cv2.contourArea), img.shape[:2], target, camera
            )
            if contours
            else 0.0
        )

    gcam = max(
        (goal_wrist_camera(None), goal_wrist_camera(HOME)), key=lambda cam: fit(g, cam)
    )
    if fit(g, gcam) < 0.78:
        return None
    if proprio is None:
        cmask, gmask = fixture(c), fixture(g)
        if np.sum(cmask & gmask) / max(1, np.sum(cmask | gmask)) < 0.90:
            return None
        ccam = gcam
    else:
        ccam = wrist_camera(proprio)
        if fit(c, ccam) < 0.78:
            return None
    right = _side_camera(encoded(r), g_wire)
    if fit(r, right) < 0.72:
        return None

    def add(views, wrist, wrist_image):
        out = dict(views)
        for role, (eye, axes, focal) in (("wrist", wrist), ("right", right)):
            v = views.get(role, {"detections": [], "fixture_keypoints": None})
            if v.get("camera_from_fixture") is None:
                R = np.diag([1.0, -1.0, 1.0]) @ axes.T
                contour_image = wrist_image if role == "wrist" else r
                contours, _ = cv2.findContours(
                    fixture(contour_image).astype(np.uint8),
                    cv2.RETR_EXTERNAL,
                    cv2.CHAIN_APPROX_SIMPLE,
                )
                if not contours:
                    continue
                obs = np.zeros(contour_image.shape[:2], np.uint8)
                cv2.drawContours(
                    obs, [cv2.convexHull(max(contours, key=cv2.contourArea))], -1, 1, 1
                )
                hull = cv2.convexHull(
                    np.rint(
                        _project(_fixture_vertices(origin, yaw), (eye, axes, focal))
                    ).astype(np.int32)
                )
                pred = np.zeros_like(obs)
                cv2.polylines(pred, [hull], True, 1, 1)
                d0 = cv2.distanceTransform(1 - obs, cv2.DIST_L2, 3)[pred.astype(bool)]
                d1 = cv2.distanceTransform(1 - pred, cv2.DIST_L2, 3)[obs.astype(bool)]
                rmse = float(np.sqrt(np.mean(np.r_[d0, d1] ** 2)))
                out[role] = dict(
                    v,
                    camera_from_fixture={
                        "rotation": R @ rotation,
                        "translation": R @ (base - eye),
                        "focal": focal,
                        "inliers": 0,
                        "reprojection_rmse_px": rmse,
                        "method": "fixture_silhouette",
                    },
                )
        return out

    return add(current_views, ccam, c), add(goal_views, gcam, g)


def _added_material(
    current_images, goal_images, current_views, goal_views, support, source
):
    """Require a changed bright rim by the bolt head in a registered fixed view."""
    diameter = SIZE[support.class_name]
    floor = np.array(support.base_xyz)
    head = HEAD_HEIGHT[diameter]
    outer = {
        "washer_m12": 0.024,
        "washer_m16": 0.030,
        "washer_m20": 0.037,
        "washer_m33": 0.060,
    }.get(source) or 1.7 * SIZE[source] / 1000
    inner = (SIZE[source] + (1 if source.startswith("washer") else 0)) * 0.001
    a = np.arange(24) * 2 * np.pi / 24
    c = np.column_stack((np.cos(a), np.sin(a)))
    for role in ("right", "left", "wrist"):
        if role not in current_images or role not in goal_images:
            continue
        cam = goal_views.get(role, {}).get("camera_from_fixture")
        cur = current_views.get(role, {}).get("camera_from_fixture")
        if cam is None or cur is None:
            continue
        pts = (
            np.vstack(
                [
                    np.column_stack((c * outer / 2, np.full(24, z)))
                    for z in (head, head + THICKNESS[source])
                ]
            )
            + floor
        )
        uv = _project_support(pts, cam)
        if np.max(np.linalg.norm(uv - _project_support(pts, cur), axis=1)) > 1.5:
            continue
        roi = np.zeros((360, 640), np.uint8)
        cv2.fillConvexPoly(roi, cv2.convexHull(np.rint(uv).astype(np.int32)), 1)
        shank = (
            np.column_stack((c * inner / 2, np.full(24, head + THICKNESS[source])))
            + floor
        )
        cv2.fillConvexPoly(
            roi,
            cv2.convexHull(np.rint(_project_support(shank, cam)).astype(np.int32)),
            0,
        )
        before = current_images[role].astype(np.int16)
        after = goal_images[role].astype(np.int16)
        delta = (after - before).mean(2)
        added = (delta > 18) & (np.ptp(after, axis=2) < 48) & roi.astype(bool)
        if added.sum() >= max(8, 0.075 * roi.sum()):
            return True
    return False


def ground_support_views(
    current_images,
    current_views,
    goal_images,
    goal_views,
    *,
    source_class=None,
    proprio=None,
):
    """Return augmented current and goal views or None when evidence disagrees.

    Call only for a requested nut/washer-on-standing-bolt relation. The same
    augmented predictions can be used for inference and subsequent verification.
    Goal-free instruction fallback requires two current observations.
    """
    if any(
        current_views.get(r, {}).get("camera_from_fixture") is None
        for r in ("wrist", "right")
    ):
        registered = register_support_views(
            current_images, current_views, goal_images, goal_views, proprio
        )
        if registered is None:
            return None
        current_views, goal_views = registered
    support = observe_standing_support(current_images, current_views)
    if support is None:
        return None
    current = _attach_support(current_views, support)
    if current is None:
        return None
    goals = goal_views
    if goal_images:
        if source_class not in THICKNESS or not _added_material(
            current_images,
            goal_images,
            current_views,
            goal_views,
            support,
            source_class,
        ):
            return None
        verified = _goal_shank(goal_images, goal_views, support)
        if verified is None:
            return None
        goals = _attach_support(goal_views, verified)
        if goals is None:
            return None
    return current, goals, support


def _selectors_match(clause, name, dest):
    """Bind *every* metric token to its noun. Unknown or unbound sizes veto."""
    seat, _, _, support = dest
    comparative = re.search(
        r"\b(smaller|smallest|larger|largest|biggest) (?:hex )?(hole|bore|pocket|recess)",
        clause,
    )
    if comparative:
        kind = "hex" if comparative[2] in ("pocket", "recess") else "bore"
        diameter = (
            {"hex": 24, "bore": 16}
            if comparative[1] in ("smaller", "smallest")
            else {"hex": 36, "bore": 30}
        )[kind]
        if seat != f"{kind}_m{diameter}":
            return False
    for match in METRIC.finditer(clause):
        after = re.match(r"\s+" + TARGET_NOUN + r"\b", clause[match.end() :])
        before = re.search(r"\b" + TARGET_NOUN + r"\s*$", clause[: match.start()])
        bound = after or before
        if not bound:
            return False
        noun = bound["noun"]
        family = name.split("_")[0]
        if noun == family:
            identifier = name
        elif noun in ("bolt", "washer", "shank", "post", "peg", "stud"):
            identifier = support or ""
        else:
            identifier = seat
        expected = re.search(r"_m(\d+)(?:x(\d+))?$", identifier)
        if expected is None or int(expected[1]) != int(match[1]):
            return False
        if match[2] and expected[2] != match[2]:
            return False
    return True


def _landmarks_visible(views, seat):
    if seat == "tray":
        features = list(zip(range(10, 14), TRAY_CORNERS, strict=True))
    else:
        features = [(4 + list(SEATS).index(seat), SEATS[seat])]
    for view in views.values():
        cam, points = view.get("camera_from_fixture"), view.get("fixture_keypoints")
        if cam is None or points is None or np.shape(points) != (14, 3):
            continue
        count = 0
        for index, xyz in features:
            uv, score = np.asarray(points[index])[:2], points[index][2]
            ray = cam["rotation"] @ xyz + cam["translation"]
            if score < 0.5 or ray[2] <= 0:
                continue
            projected = cam["focal"] * ray[:2] / ray[2] + [319.5, 179.5]
            if np.linalg.norm(projected - uv) <= 6:
                count += 1
        if count >= (3 if seat == "tray" else 1):
            return True
    return False


def _text_destination(name, clause, current, views, prior):
    """Return an action target only if the named source and destination are visible."""
    family = name.split("_")[0]
    if re.search(
        r"\b(leftmost|rightmost|second|third|left|right|middle|red|green|blue)\b",
        clause,
    ):
        return None
    if len(current[name].views) < 2 or current[name].confidence < 0.60:
        return None
    clause = re.sub(r"\b(?:nearer|nearest|closest) (?:to )?(?:the )?tray\b", "", clause)
    if "tray" in clause and re.search(
        r"\b(bore|hole|pocket|recess|shank|post|stud|peg)\b", clause
    ):
        return None
    if re.search(
        r"\b(shank|post|peg|stud)\b|\b(?:on|onto|over|around) (?:the |a )?(?:standing |upright )?(?:m\d+ )?bolt",
        clause,
    ):
        if family not in ("washer", "nut"):
            return None
        targets = []
        for bolt, part in current.items():
            if not bolt.startswith("bolt_") or part.confidence < 0.60:
                continue
            diameter = SIZE[bolt]
            if not _standing_supported(part, int(bolt.split("x")[1]) / 1000):
                continue
            if family == "nut" and SIZE[name] != diameter:
                continue
            if (
                family == "washer"
                and not diameter <= SIZE[name] + 1 < 1000 * HEAD_WIDTH[diameter]
            ):
                continue
            # This bound supports table or tray floor. Never assume a raised pedestal.
            if (
                part.support_base is None
                and -0.026 < part.xyz[0] < 0.125
                and abs(part.xyz[1]) < 0.115
            ):
                continue
            floor = (
                0.004
                if -0.121 < part.xyz[0] < -0.026 and abs(part.xyz[1]) < 0.111
                else 0.0
            )
            if part.support_base is not None:
                floor = part.support_base[2]
            xyz = (*part.xyz[:2], floor + HEAD_HEIGHT[diameter] + THICKNESS[name] / 2)
            dest = ("on:" + bolt, xyz, "over_shank", bolt)
            if _selectors_match(clause, name, dest):
                targets.append(dest)
        return targets[0] if len(targets) == 1 else None
    if re.search(r"\btray\b", clause):
        if not _landmarks_visible(views, "tray"):
            return None
        pose = (
            "standing_on_head"
            if re.search(r"\b(standing|upright)\b", clause)
            else "any"
        )
        if pose == "standing_on_head" and family != "bolt":
            return None
        # Without a goal coordinate, use only an observed clear central area.
        if any(
            n != name
            and np.linalg.norm(part.xyz[:2] - TRAY_CENTER) < 0.06
            and part.xyz[2] < 0.09
            for n, part in current.items()
        ):
            return None
        return "tray", (*TRAY_CENTER, 0.004), pose, None
    match = re.search(r"\b(hole|bore|pocket|recess)\b", clause)
    if not match:
        return None
    kind = "hex" if match[1] in ("pocket", "recess") else "bore"
    if (kind == "hex") != (family == "nut"):
        return None
    if re.search(
        r"\b(largest|biggest|smallest) (?:hex )?(?:hole|bore|pocket|recess)", clause
    ):
        diameter = (
            {"hex": 24, "bore": 16} if "smallest" in clause else {"hex": 36, "bore": 30}
        )[kind]
    elif family == "washer":
        specified = re.search(r"m(\d+)\s+(?:hole|bore)|(?:hole|bore)\s+m(\d+)", clause)
        if not specified:
            return None
        diameter = int(specified[1] or specified[2])
    else:
        diameter = SIZE[name]
    seat = f"{kind}_m{diameter}"
    if seat not in SEATS:
        return None
    support = None
    if re.search(r"(through|on top of|on) (?:the |a )?washer", clause):
        available = {
            a.source_class
            for a in prior
            if a.source_class.startswith("washer_") and a.seat_name == seat
        }
        available.update(
            n
            for n, part in current.items()
            if n.startswith("washer_")
            and _destination(n, part, current, "hole") is not None
            and _destination(n, part, current, "hole")[0] == seat
        )
        if family != "bolt" or len(available) != 1:
            return None
        support = available.pop()
    if not _landmarks_visible(views, seat):
        return None
    if any(
        n not in (name, support)
        and np.linalg.norm(part.xyz[:2] - SEATS[seat][:2]) < 0.024
        and abs(part.xyz[2] - 0.115) < 0.035
        for n, part in current.items()
    ):
        return None
    return (
        seat,
        SEATS[seat],
        "flat_over_bore" if family == "washer" else "inserted",
        support,
    )


def infer_assignments(
    instruction,
    current_views,
    goal_views,
    *,
    completed=(),
    current_images=None,
    goal_images=None,
    proprio=None,
    supplemental_current=None,
    supplemental_goals=None,
) -> list[Assignment]:
    """Return a complete ordered plan; [] means abstain and reobserve.

    source_xyz is the triangulated visible centre, not a grasp TCP. order is
    zero-based instruction order, also a valid ordering for independent goals.
    Pass only prior Assignment objects visually verified complete in this episode
    as completed. Returned assignments omit completed operations. Text fallback
    is labelled evidence="instruction" and capped at 0.69 confidence.
    Confidence measures geometric agreement and detector confidence, not a
    calibrated success probability. Duplicate same-class instances abstain.
    """
    if not isinstance(instruction, str) or not instruction.strip():
        return []
    if re.search(r"\b(not|never|avoid|except)\b", instruction.lower()):
        return []
    instruction = METRIC.sub(
        lambda m: "m" + m[1] + ("x" + m[2] if m[2] else ""), instruction.lower()
    )
    if re.search(
        r"\b(leftmost|rightmost|second|third|left|right|middle|red|green|blue)\b",
        instruction,
    ):
        return []
    if current_images is not None and re.search(
        r"\b(shank|post|peg|stud)\b|(?:on|onto|over|around) (?:the |a )?(?:standing |upright )?(?:m\d+ )?bolt",
        instruction,
    ):
        noun = PART_PATTERN.search(instruction)
        observed = {
            d["class_name"]
            for view in current_views.values()
            for d in view.get("detections", ())
            if d["confidence"] >= 0.35
        }
        sources = _candidates(noun[1], instruction, {}, observed) if noun else []
        if len(sources) != 1 or sources[0] not in THICKNESS:
            return []
        grounded = ground_support_views(
            current_images,
            current_views,
            goal_images,
            goal_views,
            source_class=sources[0],
            proprio=proprio,
        )
        if grounded is None:
            return []
        current_views, goal_views, _ = grounded
    ambiguous = _ambiguous_classes(current_views) | _ambiguous_classes(goal_views)
    current = (supplemental_current or {}) | _localize(current_views)
    goals = (supplemental_goals or {}) | _localize(goal_views)
    observed = {
        d["class_name"]
        for view in current_views.values()
        for d in view.get("detections", ())
        if d.get("confidence", 0) >= 0.35
    }
    observed.update(supplemental_current or {})
    moved = {
        n
        for n in current.keys() & goals.keys()
        if np.linalg.norm(current[n].xyz - goals[n].xyz) >= 0.014
    }
    completed = tuple(completed)
    observed.update(a.source_class for a in completed)
    done = {
        (a.source_class, a.seat_name, a.target_pose, a.support_class) for a in completed
    }
    assignments = []
    used = set()
    if not PART_PATTERN.search(instruction.lower()):
        if METRIC.search(instruction.lower()) or not re.search(
            r"\b(match|shown|pictured|recreate)\b", instruction.lower()
        ):
            return []
        # The instruction gives no order. A shared support without explicit
        # sequencing cannot be dispatched safely, so abstain on shared seats.
        for name in sorted(moved):
            dest = _visual_destination(name, goals[name], goals)
            if (
                dest is None
                or min(current[name].confidence, goals[name].confidence) < 0.4
            ):
                return []
            if any(a.seat_name == dest[0] for a in assignments):
                return []
            assignments.append(
                _assignment(name, current[name], goals[name], dest, len(assignments))
            )
        return [
            a
            for a in assignments
            if (a.source_class, a.seat_name, a.target_pose, a.support_class) not in done
        ]
    text = re.sub(
        r"\b(?:pick up|grasp|take) (?:the |a )?((?:(?:smaller|larger) )?(?:bolt|washer|nut)) and (?:put|place|drop|set) it\b",
        r"place the \1",
        instruction.lower(),
    )
    clauses = re.split(r"\s*,?\s*\b(?:and then|then|and)\b\s*", text)
    for order, clause in enumerate(clauses):
        # Qualifying the supporting bolt requires a relative ranking of support
        # instances. This matcher only ranks the movable subject.
        if re.search(
            r"\b(?:post|shank|on|onto|over|around)\b.*\b(?:smaller|smallest|larger|largest|nearer|nearest) bolt",
            clause,
        ):
            return []
        match = PART_PATTERN.search(clause)
        if not match:
            return []
        receipt = next(
            (
                a
                for a in completed
                if a.order == order and a.instruction_clause == clause
            ),
            None,
        )
        if receipt is not None:
            used.add(receipt.source_class)
            continue
        candidates = []
        names = _candidates(match[1], clause, current, observed)
        for name in names:
            if name in used or name not in moved:
                continue
            start, goal = current[name], goals[name]
            destination = _destination(name, goal, goals, clause)
            generic_goal = re.search(r"\b(shown|pictured|goal|fixture)\b", clause)
            named_seat = re.search(
                r"\b(tray|pocket|bore|hole|shank|post|peg|bolt)\b",
                clause[match.end() :],
            )
            if destination is None and generic_goal and not named_seat:
                destination = _visual_destination(name, goal, goals)
            confidence = min(start.confidence, goal.confidence)
            if (
                destination
                and confidence >= 0.4
                and _selectors_match(clause, name, destination)
            ):
                candidates.append(_assignment(name, start, goal, destination, order))
        if not candidates and len(names) == 1 and names[0] not in used:
            name = names[0]
            if name in current:
                dest = _text_destination(
                    name, clause, current, current_views, (*completed, *assignments)
                )
                if dest and _selectors_match(clause, name, dest):
                    # Do not override a different same-family part visibly moving
                    # to this exact target while the requested source vanishes.
                    if any(
                        other != name
                        and other.startswith(match[1] + "_")
                        and goals[other].confidence >= 0.60
                        and (
                            relation := _destination(other, goals[other], goals, clause)
                        )
                        and relation[0] == dest[0]
                        for other in moved
                    ):
                        return []
                    visible_goal = goals.get(name)
                    # Reliable, contradictory image evidence vetoes text fallback.
                    if visible_goal is not None and visible_goal.confidence >= 0.6:
                        return []
                    already_there = _destination(name, current[name], current, clause)
                    if already_there and already_there[0] == dest[0]:
                        # A centroid alone cannot certify a precision insertion;
                        # reobserve instead of issuing the same manipulation.
                        return []
                    seat, xyz, pose, support = dest
                    candidates.append(
                        Assignment(
                            name,
                            tuple(current[name].xyz),
                            seat,
                            xyz,
                            pose,
                            min(0.69, 0.8 * current[name].confidence),
                            order,
                            support,
                            "instruction",
                        )
                    )
        if len(candidates) != 1:
            return []
        # A duplicate target is not a missing goal that instruction fallback
        # may replace. Apply this veto only to the chosen subject/live support;
        # unrelated duplicate clutter cannot invalidate a grounded assignment.
        if {candidates[0].source_class, candidates[0].support_class} & ambiguous:
            return []
        support = candidates[0].support_class
        if support and (
            support not in current or (support in moved and support not in used)
        ):
            return []
        chosen = replace(candidates[0], instruction_clause=clause)
        if (
            chosen.source_class,
            chosen.seat_name,
            chosen.target_pose,
            chosen.support_class,
        ) not in done:
            assignments.append(chosen)
        used.add(chosen.source_class)
    return assignments
