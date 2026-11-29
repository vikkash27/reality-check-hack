"""Bounded multiview prism/ring projection fit for released flat-part tilt."""
import math

import cv2
import numpy as np


def _axes(tilts, azimuths):
    tilt, azimuth = np.meshgrid(tilts, azimuths, indexing="ij")
    return np.column_stack((np.sin(tilt.ravel()) * np.cos(azimuth.ravel()),
                            np.sin(tilt.ravel()) * np.sin(azimuth.ravel()),
                            np.cos(tilt.ravel())))


def fit_flat_tilt(name, dimensions, center, matches):
    """Return a measured normal only with independent, intact silhouette views."""
    directions = np.column_stack((np.cos(np.arange(12) * math.pi / 12),
                                  np.sin(np.arange(12) * math.pi / 12)))
    features = []
    for camera, _uv, detection in matches:
        if detection.get("confidence", 0.0) < 0.6:
            continue
        contours, _ = cv2.findContours(np.asarray(detection["mask"], dtype=np.uint8),
                                      cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            continue
        outline = max(contours, key=cv2.contourArea)[:, 0].astype(float)
        if len(outline) < 5 or np.any(outline.min(0) < 2) or np.any(outline.max(0) > [637, 357]):
            continue
        projected = outline @ directions.T
        widths = np.ptp(projected, axis=0)
        if widths.max() < 8:
            continue
        features.append((camera, widths))
    if len(features) < 2:
        return None
    rays = np.array([(center - camera.eye) / np.linalg.norm(center - camera.eye)
                     for camera, _ in features])
    if np.min(rays @ rays.T) > math.cos(math.radians(10)):
        return None
    thickness, radius, _ = dimensions
    nut = name.startswith("nut_")
    normals = _axes(np.deg2rad(np.arange(0, 91, 5)), np.deg2rad(np.arange(0, 360, 15)))
    spins = np.deg2rad(np.arange(0, 60, 10)) if nut else np.array([0.0])
    normals = np.repeat(normals, len(spins), axis=0)
    spin = np.tile(spins, len(normals) // len(spins))
    u = np.cross(normals, np.where(abs(normals[:, 2:3]) > .85, [1., 0., 0.], [0., 0., 1.]))
    u /= np.linalg.norm(u, axis=1)[:, None]
    v = np.cross(normals, u)
    samples = 6 if nut else 32
    angles = np.arange(samples) * math.tau / samples
    angles = angles[None, :] + spin[:, None]
    outer = radius / math.cos(math.pi / 6) if nut else radius
    ring = outer * (u[:, None] * np.cos(angles)[..., None]
                    + v[:, None] * np.sin(angles)[..., None])
    points = np.concatenate((ring + normals[:, None] * thickness / 2,
                             ring - normals[:, None] * thickness / 2), axis=1) + center
    errors = np.zeros(len(normals))
    for camera, observed in features:
        pixels = camera.pixels(points)
        widths = np.ptp(pixels @ directions.T, axis=1)
        errors += np.mean(abs(widths - observed) / np.maximum(8., observed), axis=1)
    errors /= len(features)
    best = int(errors.argmin())
    if errors[best] > 0.10:
        return None
    # Suppress a tilt claim when equally plausible projections span the threshold.
    plausible = np.arccos(np.clip(normals[errors <= errors[best] + 0.015, 2], -1., 1.))
    if np.ptp(plausible) > math.radians(20):
        return None
    return normals[best].copy()
