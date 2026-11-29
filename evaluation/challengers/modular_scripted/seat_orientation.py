"""Verify a released planar fastener using registered image observations.

Fixtures, coordinates and calibrated pose evidence use fixture-local metres.
This module does not import the engine, perform actions or count retries.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import cv2
import numpy as np

# Published ISO/DIN outer width (across flats for nuts), bore and thickness in mm.
DIMENSIONS = {
    "nut_m12": (18, 12, 10.8),
    "nut_m16": (24, 16, 14.8),
    "nut_m20": (30, 20, 18),
    "nut_m24": (36, 24, 21.5),
    "nut_m30": (46, 30, 25.6),
    "nut_m36": (55, 36, 31),
    "washer_m12": (24, 13, 2.5),
    "washer_m16": (30, 17, 3),
    "washer_m20": (37, 21, 3),
    "washer_m33": (60, 34, 5),
}
DIRECTIONS = np.column_stack(
    (np.cos(np.arange(8) * np.pi / 8), np.sin(np.arange(8) * np.pi / 8))
)


@dataclass(frozen=True)
class SeatPoseEvidence:
    """Live, fixture-relative measurements from a calibrated provider.

    center_radius_m includes uncertainty in the absolute target center and
    registration. Both the position and face normal bounds must apply to
    the current observed instance and assumed support.
    """

    center_xyz: tuple[float, float, float]
    face_normal: tuple[float, float, float]
    center_radius_m: float
    normal_radius_deg: float
    yaw_error_deg: float | None = None
    yaw_radius_deg: float | None = None


@dataclass(frozen=True)
class SeatReferenceAccuracy:
    """External calibration for this class, camera rig and reference-match gate.

    The positional radii include absolute target/landmark error AND systematic
    template-registration bias. tilt_upper_deg bounds the current face angle
    for matched silhouettes, not merely the nominal goal's angle.
    """

    xy_radius_m: float
    height_radius_m: float
    tilt_upper_deg: float
    yaw_upper_deg: float | None = None


@dataclass(frozen=True)
class SeatingAssessment:
    state: str  # seated / edge / misaligned / uncertain
    reason: str
    roles: tuple[str, ...]
    tilt_interval_deg: tuple[float, float] | None = None
    xy_upper_m: float | None = None
    height_upper_m: float | None = None


def _view(view, name):
    if not view:
        return None
    dets = [
        d
        for d in view.get("detections", ())
        if d["class_name"] == name and d["confidence"] >= 0.50
    ]
    cam = view.get("camera_from_fixture")
    if len(dets) != 1 or cam is None or dets[0].get("occluded", False):
        return None
    m = np.asarray(dets[0]["mask"], np.uint8)
    if m.shape != (360, 640) or np.count_nonzero(m) < 32:
        return None
    m = (m != 0).astype(np.uint8)
    cs, h = cv2.findContours(m, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    if not cs:
        return None
    main = max(range(len(cs)), key=lambda i: cv2.contourArea(cs[i]))
    points = cs[main][:, 0, :].astype(float)
    if (
        len(points) < 5
        or np.any(points.min(0) < 2)
        or np.any(points.max(0) > [637, 357])
    ):
        return None
    outer = cv2.contourArea(cs[main])
    if (
        outer < 24
        or sum(
            cv2.contourArea(c) for i, c in enumerate(cs) if i != main and h[0, i, 3] < 0
        )
        > 0.12 * outer
    ):
        return None
    holes = [
        cv2.contourArea(c)
        for i, c in enumerate(cs)
        if h[0, i, 3] == main and len(c) >= 5
    ]
    hole = max(holes, default=0.0)
    return cam, m, np.ptp(points @ DIRECTIONS.T, axis=0), hole


def _geometry(cam, xyz):
    r = np.asarray(cam["rotation"], float)
    t = np.asarray(cam["translation"], float)
    p = r @ xyz + t
    if p[2] <= 0 or not np.isfinite(p).all():
        return None
    J = cam["focal"] / p[2] * (r[:2] - p[:2, None] / p[2] * r[2])
    ray = xyz + r.T @ t
    return J, ray / np.linalg.norm(ray)


@lru_cache(maxsize=16)
def _shapes(name):
    width, bore, thick = np.array(DIMENSIONS[name]) * 0.001
    tilts = []
    axes = []
    shapes = []
    for tilt in range(0, 91, 5):
        angle = np.radians(tilt)
        for az in np.radians(
            [0] if tilt == 0 else np.arange(0, 360 if tilt < 90 else 180, 15)
        ):
            normal = np.array(
                [np.sin(angle) * np.cos(az), np.sin(angle) * np.sin(az), np.cos(angle)]
            )
            x = np.array([-np.sin(az), np.cos(az), 0])
            y = np.cross(normal, x)
            is_nut = name.startswith("nut")
            for yaw in np.radians([0, 20, 40] if is_nut else [0]):
                theta = (
                    np.arange(6 if is_nut else 18) * 2 * np.pi / (6 if is_nut else 18)
                    + yaw
                )
                radius = width / (2 * np.cos(np.pi / 6)) if is_nut else width / 2
                ring = radius * (
                    np.cos(theta)[:, None] * x + np.sin(theta)[:, None] * y
                )
                shapes.append(
                    np.vstack([ring - thick * normal / 2, ring + thick * normal / 2])
                )
                axes.append(normal)
                tilts.append(tilt)
    return np.asarray(shapes), np.asarray(axes), np.asarray(tilts), bore, thick


def _pose_family(name, data, target):
    shapes, axes, tilts, bore, thick = _shapes(name)
    losses = []
    for cam, _, span, hole in data.values():
        projected = _geometry(cam, target)
        if projected is None:
            continue
        J, ray = projected
        pred = np.ptp(shapes @ (DIRECTIONS @ J).T, axis=1)
        # Pocket walls obscure the low outline in oblique side views. An
        # oversized prediction there is weaker evidence than an undersized one.
        scale = np.maximum(9, span)
        diff = (pred - span) / scale
        if abs(ray[2]) < 0.65:
            diff = np.where(diff > 0, diff * 0.48, diff)
        score = np.mean(np.abs(diff), axis=1)
        if hole >= 7:
            # Intersection of both projected apertures of a through-bore.
            cosine = np.clip(np.abs(axes @ ray), 0.001, 1.0)
            ratio = np.clip(thick * np.sqrt(1 - cosine**2) / (bore * cosine), 0, 1)
            area = (
                (bore / 2) ** 2 * 2 * (np.arccos(ratio) - ratio * np.sqrt(1 - ratio**2))
            )
            area *= cosine * np.linalg.norm(np.cross(J[0], J[1]))
            score += (
                0.35 * np.abs(np.sqrt(area) - np.sqrt(hole)) / max(4, np.sqrt(hole))
            )
        losses.append(score)
    if len(losses) < 2:
        return None
    loss = np.mean(losses, axis=0)
    best = loss.min()
    if best > 0.32:
        return None
    acceptable = tilts[loss <= best + 0.033]
    return (
        (int(acceptable.min()), int(acceptable.max())),
        float(best),
        int(tilts[np.argmin(loss)]),
    )


def _center_supported(cam, mask, xyz):
    ray = np.asarray(cam["rotation"]) @ xyz + cam["translation"]
    if ray[2] <= 0:
        return False
    uv = cam["focal"] * ray[:2] / ray[2] + [319.5, 179.5]
    yy, xx = np.nonzero(mask)
    return (
        xx.min() - 2 <= uv[0] <= xx.max() + 2 and yy.min() - 2 <= uv[1] <= yy.max() + 2
    )


def _reference_agreement(data, ref, target):
    matrices = []
    offsets = []
    rays = []
    roles = []
    for role, (cam, m, span, _) in data.items():
        if role not in ref:
            continue
        gcam, g, _, _ = ref[role]
        if not all(
            np.allclose(cam[k], gcam[k], atol=1e-5, rtol=0)
            for k in ("rotation", "translation", "focal")
        ):
            continue
        y, x = np.nonzero(m)
        yg, xg = np.nonzero(g)
        shift = np.array([x.mean() - xg.mean(), y.mean() - yg.mean()])
        dx, dy = np.rint(-shift).astype(int)
        aligned = cv2.warpAffine(
            m, np.float32([[1, 0, dx], [0, 1, dy]]), (640, 360), flags=cv2.INTER_NEAREST
        )
        union = np.count_nonzero(aligned | g)
        if (
            np.count_nonzero(aligned & g) / union < 0.94
            or np.mean(abs(span - ref[role][2])) > 1.0
        ):
            continue
        camera_point = cam["rotation"] @ target + cam["translation"]
        predicted = cam["focal"] * camera_point[:2] / camera_point[2] + [319.5, 179.5]
        yy, xx = np.nonzero(g)
        if not (
            xx.min() - 2 <= predicted[0] <= xx.max() + 2
            and yy.min() - 2 <= predicted[1] <= yy.max() + 2
        ):
            return None
        J, ray = _geometry(cam, target)
        matrices.append(J)
        offsets.extend(shift)
        rays.append(ray)
        roles.append(role)
    if (
        len(roles) < 2
        or max(np.linalg.norm(np.cross(a, b)) for a in rays for b in rays) < 0.35
    ):
        return None
    J = np.vstack(matrices)
    # Pixel correspondence uncertainty propagated through independent cameras.
    if np.linalg.cond(J.T @ J) > 100:
        return None
    inverse = np.linalg.pinv(J)
    delta = inverse @ np.asarray(offsets)
    residual = np.max(abs(J @ delta - offsets))
    if residual > 0.75:
        return None
    # Conservative componentwise propagation of a subpixel contour shift.
    err = (0.4 + residual) * np.abs(inverse).sum(axis=1)
    xy, z = np.linalg.norm(delta[:2]), abs(delta[2])
    xy_err = np.linalg.norm(err[:2])
    angular_resolution = np.degrees(
        np.arctan2(1.0, min(data[r][2].max() / 2 for r in roles))
    )
    return (
        tuple(roles),
        xy + xy_err,
        z + err[2],
        max(0.0, xy - xy_err),
        max(0.0, z - err[2]),
        angular_resolution,
    )


def assess_seat_orientation(
    class_name,
    current_views,
    goal_views,
    target_center_xyz,
    *,
    xy_tolerance_m,
    height_tolerance_m,
    tilt_tolerance_deg,
    yaw_tolerance_deg=None,
    pose=None,
    reference_accuracy=None,
):
    """Assess observed geometry, after release, against its inferred target.

    current_views and goal_views are role-keyed ViewPredictions. For a positive
    image-only match the reference must depict this same part seated at the
    supplied target. Empty, occluded or inconsistent evidence is uncertain.
    """

    def uncertain(reason, roles=()):
        return SeatingAssessment("uncertain", reason, tuple(roles))

    target = np.asarray(target_center_xyz, float)
    if (
        class_name not in DIMENSIONS
        or target.shape != (3,)
        or not np.isfinite(target).all()
        or (yaw_tolerance_deg is not None and not (0 <= yaw_tolerance_deg < np.inf))
        or not all(
            np.isfinite(v) and v > 0
            for v in [xy_tolerance_m, height_tolerance_m, tilt_tolerance_deg]
        )
    ):
        return uncertain("invalid_target_or_tolerance")
    # User-specified strict absolute acceptance. A looser caller cannot
    # silently restore the organiser's 2-mm diagnostic tolerance.
    height_tolerance_m = min(0.001, height_tolerance_m)
    tilt_tolerance_deg = min(10.0, tilt_tolerance_deg)
    data = {
        r: x
        for r, v in current_views.items()
        if (x := _view(v, class_name)) is not None
    }
    roles = tuple(sorted(data))
    if len(data) < 2:
        return uncertain("insufficient_independent_views", roles)
    rays = [_geometry(c, target) for c, *_ in data.values()]
    if (
        any(x is None for x in rays)
        or max(np.linalg.norm(np.cross(a[1], b[1])) for a in rays for b in rays) < 0.35
    ):
        return uncertain("insufficient_parallax", roles)
    ref = {
        r: x for r, v in goal_views.items() if (x := _view(v, class_name)) is not None
    }
    bounds = _pose_family(class_name, data, target)
    agreement = _reference_agreement(data, ref, target)
    if pose is not None:
        n = np.asarray(pose.face_normal, float)
        xyz = np.asarray(pose.center_xyz, float)
        if (
            n.shape == (3,)
            and xyz.shape == (3,)
            and np.isfinite(n).all()
            and np.isfinite(xyz).all()
            and 0.9 < np.linalg.norm(n) < 1.1
            and 0 <= pose.normal_radius_deg <= 90
            and 0 <= pose.center_radius_m < 0.1
        ):
            tilt = np.degrees(np.arccos(np.clip(abs(n[2]) / np.linalg.norm(n), 0, 1)))
            lo = max(0.0, tilt - pose.normal_radius_deg)
            hi = min(90.0, tilt + pose.normal_radius_deg)
            if bounds and (hi < bounds[0][0] - 10 or lo > bounds[0][1] + 10):
                return uncertain("pose_and_masks_disagree", roles)
            xy = np.linalg.norm(xyz[:2] - target[:2]) + pose.center_radius_m
            z = abs(xyz[2] - target[2]) + pose.center_radius_m
            if lo >= 65:
                return SeatingAssessment(
                    "edge", "bounded_face_normal", roles, (lo, hi), xy, z
                )
            if (
                lo >= tilt_tolerance_deg
                or xy - 2 * pose.center_radius_m > xy_tolerance_m
                or z - 2 * pose.center_radius_m > height_tolerance_m
            ):
                return SeatingAssessment(
                    "misaligned",
                    "bounded_pose_outside_tolerance",
                    roles,
                    (lo, hi),
                    xy,
                    z,
                )
            yaw_ok = yaw_tolerance_deg is None
            if (
                yaw_tolerance_deg is not None
                and pose.yaw_error_deg is not None
                and pose.yaw_radius_deg is not None
                and pose.yaw_radius_deg >= 0
            ):
                yaw_ok = (
                    abs(pose.yaw_error_deg) + pose.yaw_radius_deg <= yaw_tolerance_deg
                )
                if abs(pose.yaw_error_deg) - pose.yaw_radius_deg > yaw_tolerance_deg:
                    return SeatingAssessment(
                        "misaligned",
                        "hex_yaw_outside_tolerance",
                        roles,
                        (lo, hi),
                        xy,
                        z,
                    )
            if (
                hi < tilt_tolerance_deg
                and xy <= xy_tolerance_m
                and z <= height_tolerance_m
                and yaw_ok
                and bounds
                and not (
                    agreement
                    and (
                        agreement[3] > xy_tolerance_m
                        or agreement[4] > height_tolerance_m
                    )
                )
                and all(
                    _center_supported(cam, mask, xyz) for cam, mask, *_ in data.values()
                )
            ):
                return SeatingAssessment(
                    "seated",
                    "bounded_pose_and_multiview_geometry",
                    roles,
                    (lo, hi),
                    xy,
                    z,
                )
    if agreement:
        shared, xy, z, xy_low, z_low, angular_resolution = agreement
        if xy_low > xy_tolerance_m or z_low > height_tolerance_m:
            return SeatingAssessment(
                "misaligned", "multiview_reference_offset", shared, None, xy, z
            )
        if reference_accuracy is not None:
            acc = reference_accuracy
            if all(
                np.isfinite(v) and v >= 0
                for v in [acc.xy_radius_m, acc.height_radius_m, acc.tilt_upper_deg]
            ):
                xy += acc.xy_radius_m
                z += acc.height_radius_m
                hi = max(acc.tilt_upper_deg, angular_resolution)
                yaw_ok = yaw_tolerance_deg is None or (
                    acc.yaw_upper_deg is not None
                    and np.isfinite(acc.yaw_upper_deg)
                    and 0 <= acc.yaw_upper_deg <= yaw_tolerance_deg
                )
                if (
                    hi < tilt_tolerance_deg
                    and xy <= xy_tolerance_m
                    and z <= height_tolerance_m
                    and yaw_ok
                    and bounds
                    and bounds[0][0] <= tilt_tolerance_deg
                    and bounds[2] <= 20
                ):
                    return SeatingAssessment(
                        "seated",
                        "calibrated_reference_and_multiview_geometry",
                        shared,
                        (0.0, hi),
                        xy,
                        z,
                    )
        # A tight correspondence is relative to the goal photograph and gives
        # no absolute height guarantee until the calibration above is supplied.
        if bounds and bounds[0][0] <= tilt_tolerance_deg and bounds[2] <= 20:
            return uncertain("reference_matches_but_absolute_bounds_unproven", shared)
    if bounds:
        interval, loss, best_tilt = bounds
        if loss <= 0.14 and (
            interval[0] >= 65
            or (len(roles) >= 3 and interval[0] >= 50 and best_tilt >= 80)
        ):
            return SeatingAssessment("edge", "multiview_edge_family", roles, interval)
        if loss <= 0.16 and interval[0] > tilt_tolerance_deg + 5:
            return SeatingAssessment(
                "misaligned", "multiview_tilt_outside_tolerance", roles, interval
            )
    return uncertain("orientation_or_seating_bounds_unresolved", roles)
