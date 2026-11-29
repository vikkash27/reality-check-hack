"""Conservative size resolution and released-part checks from registered RGB views."""

from __future__ import annotations

from itertools import combinations

import cv2
import numpy as np

from .generic_skills import BOLTS, FLAT_PARTS, POCKET_DEPTH
from .goal_assignment import Part, _fit_rays
from .optical_perception import DIRECTIONS, _models, _point, _project_fixture, _ray
from .perception import CLASSES


def _mask_observation(role, index, detection, camera):
    mask = np.asarray(detection["mask"], dtype=np.uint8)
    yy, xx = np.nonzero(mask)
    if len(xx) < 12 or min(xx.min(), yy.min(), 639 - xx.max(), 359 - yy.max()) < 3:
        return None
    contour = cv2.convexHull(np.column_stack((xx, yy)).astype(np.float32))[:, 0]
    area = cv2.contourArea(contour)
    if area < 12 or len(xx) / area < 0.55:
        return None
    uv = np.array([xx.mean(), yy.mean()])
    spans = np.ptp(contour @ DIRECTIONS.T, axis=0)
    return {
        "role": role,
        "index": index,
        "detection": detection,
        "camera": camera,
        "ray": _ray(uv, camera),
        "spans": spans,
        "area": area,
        "pixels": len(xx),
    }


def _size_fit(center, observations, family):
    """Fit the same physical outline and orientation in two independent cameras."""
    ranked = []
    for name, outlines in _models():
        if not name.startswith(family + "_"):
            continue
        score = np.zeros(len(outlines))
        for observed in observations:
            pixels = _project_fixture(outlines + center, observed["camera"])
            spans = np.ptp(pixels @ DIRECTIONS.T, axis=1)
            span_error = np.mean(
                np.abs(spans - observed["spans"]) / np.maximum(4.0, observed["spans"]),
                axis=1,
            )
            areas = np.array(
                [cv2.contourArea(cv2.convexHull(p.astype(np.float32))) for p in pixels]
            )
            area_error = np.abs(areas - observed["area"]) / max(12.0, observed["area"])
            score += 0.8 * span_error + 0.2 * area_error
        score /= len(observations)
        ranked.append((float(score.min()), name))
    ranked.sort()
    if len(ranked) < 2 or ranked[0][0] > 0.18 or ranked[1][0] - ranked[0][0] < 0.035:
        return None
    return ranked[0][1], ranked[0][0], ranked[1][0] - ranked[0][0]


def resolve_duplicate_sizes(views):
    """Resolve duplicate class proposals only with matching two-view metric silhouettes."""
    families = set()
    for view in views.values():
        names = [
            d["class_name"]
            for d in view.get("detections", ())
            if d["confidence"] >= 0.55
        ]
        families.update(name.split("_")[0] for name in names if names.count(name) > 1)
    if not families:
        return views
    result = {
        r: dict(v, detections=[dict(d) for d in v.get("detections", ())])
        for r, v in views.items()
    }
    for family in families:
        rows = []
        for role, view in views.items():
            camera = view.get("camera_from_fixture")
            if camera is None:
                continue
            for index, detection in enumerate(view.get("detections", ())):
                if (
                    not detection["class_name"].startswith(family + "_")
                    or detection["confidence"] < 0.55
                ):
                    continue
                observed = _mask_observation(role, index, detection, camera)
                if observed is not None:
                    rows.append(observed)
        proposals = []
        for first, second in combinations(rows, 2):
            if first["role"] == second["role"]:
                continue
            center = _point(first["ray"], second["ray"])
            if center is None:
                continue
            fit = _size_fit(center, (first, second), family)
            if fit is not None:
                proposals.append((fit[1], center, fit, (first, second)))
        # Conflicting associations remain ambiguous, including real same-size duplicates.
        choices = {}
        for error, center, fit, pair in sorted(proposals, key=lambda p: p[0]):
            for row in pair:
                key = row["role"], row["index"]
                candidate = (fit[0], center, error, fit[2], pair)
                if key not in choices:
                    choices[key] = candidate
                elif (
                    choices[key] is not None
                    and error - choices[key][2] < 0.035
                    and (
                        choices[key][0] != fit[0]
                        or np.linalg.norm(choices[key][1] - center) > 0.02
                    )
                ):
                    choices[key] = None
        for (role, index), chosen in choices.items():
            if chosen is None:
                continue
            name, center, error, margin, pair = chosen
            if any(choices.get((r["role"], r["index"])) is None for r in pair):
                continue
            detection = result[role]["detections"][index]
            detection["class_name"], detection["class_id"] = name, CLASSES.index(name)
            detection["confidence"] = min(float(detection["confidence"]), 1.0 - error)
            measurements = []
            for row in pair:
                camera = row["camera"]
                depth = float((camera["rotation"] @ center + camera["translation"])[2])
                metric = depth / camera["focal"]
                measurements.append(
                    {
                        "role": row["role"],
                        "mask_pixels": row["pixels"],
                        "area_m2": row["pixels"] * metric**2,
                        "span_m": (row["spans"] * metric).tolist(),
                    }
                )
            detection["geometry_evidence"] = {
                "center": center.tolist(),
                "error": error,
                "margin": margin,
                "physical_length_m": BOLTS[name][0]
                if name in BOLTS
                else FLAT_PARTS[name][0],
                "physical_diameter_m": 2
                * (BOLTS[name][3] if name in BOLTS else FLAT_PARTS[name][1]),
                "cameras": measurements,
            }
    return result


def assignment_key(episode, assignment):
    return episode, assignment.source_class, assignment.seat_name, assignment.order


def release_center(assignment):
    center = np.asarray(assignment.target_xyz, dtype=float).copy()
    name = assignment.source_class
    if assignment.support_class is not None:
        return None
    if assignment.seat_name.startswith("bore_") and name in BOLTS:
        center[2] += BOLTS[name][1] / 2
    elif assignment.seat_name.startswith("hex_") and name in FLAT_PARTS:
        center[2] += FLAT_PARTS[name][0] / 2 - POCKET_DEPTH.get(
            assignment.seat_name, 0.0
        )
    else:
        return None
    return center


def reacquire_released(assignment, views, images, previous, step):
    """Use a recent identity prior to nominate an ROI, then require fresh stereo depth."""
    if (
        previous is None
        or not 0 <= step - previous[0] <= 80
        or len(previous[1].views) < 2
    ):
        return None
    expected = release_center(assignment)
    if expected is None or np.linalg.norm(previous[1].xyz - expected) > 0.08:
        return None
    rows = []
    radius = 2 * (
        BOLTS[assignment.source_class][3]
        if assignment.source_class in BOLTS
        else FLAT_PARTS[assignment.source_class][1]
    )
    for role, view in views.items():
        camera = view.get("camera_from_fixture")
        if camera is None or role not in images:
            continue
        projected = _project_fixture(expected, camera)
        depth = float((camera["rotation"] @ expected + camera["translation"])[2])
        if depth <= 0 or not np.isfinite(projected).all():
            continue
        half = int(np.clip(radius * camera["focal"] / depth, 8, 40))
        u, v = np.rint(projected).astype(int)
        if u - half < 2 or u + half >= 638 or v - half < 2 or v + half >= 358:
            continue
        image = images[role].astype(np.int16)
        metal = (np.ptp(image, axis=2) < 44) & (image.mean(2) > 120)
        roi = metal[v - half : v + half + 1, u - half : u + half + 1].astype(np.uint8)
        count, labels, stats, centers = cv2.connectedComponentsWithStats(roi)
        candidates = []
        for index in range(1, count):
            x, y, width, height, area = stats[index]
            if (
                area < 12
                or min(x, y, roi.shape[1] - x - width, roi.shape[0] - y - height) < 1
            ):
                continue
            uv = centers[index] + [u - half, v - half]
            candidates.append((float(np.linalg.norm(uv - projected)), index, uv))
        candidates.sort(key=lambda r: r[0])
        if not candidates or (
            len(candidates) > 1 and candidates[1][0] - candidates[0][0] < 5
        ):
            continue
        _, index, uv = candidates[0]
        mask = np.zeros((360, 640), np.uint8)
        mask[v - half : v + half + 1, u - half : u + half + 1] = labels == index
        yy, xx = np.nonzero(mask)
        metric_span = max(np.ptp(xx), np.ptp(yy)) * depth / camera["focal"]
        hull = cv2.convexHull(np.column_stack((xx, yy)).astype(np.float32))
        if (
            not 0.5 * radius <= metric_span <= 1.5 * radius
            or len(xx) / max(1.0, cv2.contourArea(hull)) < 0.55
        ):
            continue
        eye, ray = _ray(uv, camera)
        rows.append((eye, ray, min(0.65, previous[1].confidence), camera, mask))
    if len(rows) < 2:
        return None
    fit = _fit_rays(rows)
    if fit is None:
        return None
    center, errors = fit
    if (
        errors.max() > 0.001
        or np.linalg.norm(center[:2] - expected[:2]) > 0.004
        or abs(center[2] - expected[2]) > 0.001
    ):
        return None
    return Part(center, min(r[2] for r in rows), rows)
