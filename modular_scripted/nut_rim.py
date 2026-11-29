"""Fit the visible upper hex rim of a flat, size-identified nut from current RGB."""

from __future__ import annotations

import math
from dataclasses import dataclass

import cv2
import numpy as np
from kinematics import TABLE_Z


# Thickness, half the across-flat dimension and nominal bore radius from the
# published fastener drawings, in metres.
SEATED_NUTS = {
    "nut_m24": (0.0215, 0.018, 0.012),
    "nut_m30": (0.0256, 0.023, 0.015),
    "nut_m36": (0.0310, 0.0275, 0.018),
}


@dataclass(frozen=True)
class NutRimFit:
    center: np.ndarray
    yaw: float
    residual_m: float
    contour_pixels: float


def flat_nut_rim(image, camera, prior, name, *, support_z=TABLE_Z):
    """Return a complete upper-face fit, or None when it is not observable.

    The camera supplies calibrated pixels/unproject methods. The current part
    identity supplies physical dimensions. A visible central opening and all six
    opposite supporting flats must agree with the part drawing before replacing
    a segmentation centroid. The body centre is below the fitted upper face.
    """
    if name not in SEATED_NUTS or camera is None or image is None or not np.isfinite(support_z):
        return None
    thickness, half_width, _ = SEATED_NUTS[name]
    center_z = support_z + thickness / 2
    prior = np.asarray(prior, dtype=float)
    image = np.asarray(image)
    if (
        prior.shape != (3,)
        or not np.isfinite(prior).all()
        or image.ndim != 3
        or image.shape[2] != 3
        or abs(camera.axes[2, 2]) < 0.45
        or abs(prior[2] - center_z) > 0.008
    ):
        return None
    neutral = np.ptp(image.astype(np.int16), axis=2) < 50
    gray = image.mean(axis=2)
    angles = np.arange(60) * math.pi / 180
    headings = angles[:, None] + np.arange(6) * math.pi / 3
    normals = np.stack((np.cos(headings), np.sin(headings)), axis=-1)
    best = None
    for level in (105, 130, 155, 180, 205):
        mask = (neutral & (gray > level)).astype(np.uint8)
        contours, hierarchy = cv2.findContours(
            mask, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE
        )
        if hierarchy is None:
            continue
        for index, contour in enumerate(contours):
            child = hierarchy[0, index, 2]
            area = cv2.contourArea(contour)
            if child < 0 or area < 60:
                continue
            opening = cv2.contourArea(contours[child])
            if not 0.05 * area < opening < 0.75 * area:
                continue
            points = [camera.unproject(p, support_z + thickness) for p in contour[:, 0]]
            if any(point is None for point in points):
                continue
            points = np.asarray(points)[:, :2]
            if not np.isfinite(points).all():
                continue
            center = (points.max(axis=0) + points.min(axis=0)) / 2
            extent = np.ptp(points, axis=0)
            if (
                np.linalg.norm(center - prior[:2]) > 0.030
                or np.any(extent < 0.78 * 2 * half_width)
                or np.any(extent > 1.45 * 2 * half_width)
            ):
                continue
            support = np.einsum("nd,akd->akn", points - center, normals).max(axis=2)
            half_widths = (support[:, :3] + support[:, 3:]) / 2
            error = np.sqrt(np.mean((half_widths - half_width) ** 2, axis=1))
            choice = int(error.argmin())
            if error[choice] > 0.0015:
                continue
            shift = np.linalg.lstsq(
                normals[choice, :3],
                (support[choice, :3] - support[choice, 3:]) / 2,
                rcond=None,
            )[0]
            refined = center + shift
            actual = ((points - refined) @ normals[choice].T).max(axis=0)
            # Reject a fitted centre supported by only one side or one flat.
            if (
                np.max(abs(actual - half_width)) > 0.0025
                or cv2.pointPolygonTest(
                    points.astype(np.float32), tuple(refined), False
                )
                <= 0
            ):
                continue
            score = float(np.sqrt(np.mean((actual - half_width) ** 2)))
            if best is None or score < best.residual_m:
                best = NutRimFit(
                    np.r_[refined, center_z],
                    float(angles[choice]),
                    score,
                    float(area),
                )
    return best
