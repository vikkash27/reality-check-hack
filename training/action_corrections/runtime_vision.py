"""Frozen RGB feature routines from adaptive c11228a, with motor code excluded.

Source attribution is retained in the snapshot ATTRIBUTION.md.
"""
from dataclasses import dataclass
from functools import lru_cache
import numpy as np
import cv2
from kinematics import TABLE_Z,on_plane,rz
from tray import detect_tray
from vision import decode,fixture,blobs
from fixture import perception


def footprint(points):
    values,axes=np.linalg.eigh(np.cov(points.T))
    return np.ptp(points@axes,axis=0)

@dataclass
class Candidate:
    kind: str
    size: int
    xy: np.ndarray
    length: float
    changed: float
    left_support: float
    error_px: float
    pixels: np.ndarray

    def summary(self):
        return dict(kind=self.kind, size=self.size, xy=self.xy.round(5).tolist(),
                    length_mm=round(1000 * self.length, 1), changed=round(self.changed, 3),
                    left_support=round(self.left_support, 3), error_px=round(self.error_px, 2))


@lru_cache(maxsize=1)
def models():
    """Public ISO outlines at each plausible tabletop orientation."""
    rows = []
    for kind, size, scale in [('bolt', 16, 1.), ('bolt', 24, 1.44), ('nut', 30, 1.)]:
        verts, _, _, heights = perception._templates(kind)
        rows.append((kind, size, verts[::3] * scale, TABLE_Z + (heights[::3] - TABLE_Z) * scale))
    angles = np.arange(24) * np.pi / 12
    ring = np.column_stack([.030 * np.cos(angles), .030 * np.sin(angles), np.zeros(24)])
    washer = np.vstack([ring + [0, 0, -.0025], ring + [0, 0, .0025]])
    rows.append(('washer', 33, washer[None], np.array([TABLE_Z + .0025])))
    return rows


def classify(pixels, camera, model_rows=None):
    # Compare silhouette widths in multiple directions. Translation is a nuisance
    # parameter. Projection retains foreshortening and fastener thickness.
    dirs = perception._DIRECTIONS[::2]
    uv = (pixels.min(0) + pixels.max(0)) / 2
    spans = np.ptp(pixels @ dirs.T, axis=0)
    best = None
    for kind, size, outlines, heights in (models() if model_rows is None else model_rows):
        centers = on_plane(uv, camera, heights)
        predicted = perception._project(outlines + centers[:, None], camera)
        widths = np.ptp(predicted @ dirs.T, axis=1)
        errors = np.abs(widths - spans).mean(1)
        idx = int(errors.argmin())
        if best is None or errors[idx] < best[0]:
            best = float(errors[idx]), kind, size, centers[idx, :2]
    return best


def _change(current, goal):
    return (current - goal).mean(2) > 19


def left_support(mask, xy):
    # The parked arm often obscures the low left camera. Treat this image as a
    # corroborating view only and allow for the public camera jitter.
    x = np.array([-.57209, .82018, -.00376])
    y = np.array([-.09034, -.05846, .99419])
    cam = np.array([1.0258, .3027, .0043]), np.column_stack([x, y, -np.cross(x, y)]), 180 / np.tan(np.deg2rad(54.9 / 2))
    u, v = np.rint(perception._project(np.r_[xy, TABLE_Z + .018], cam)).astype(int)
    patch = mask[max(0, v-15):max(0, v+16), max(0, u-15):max(0, u+16)]
    return float(patch.mean()) if patch.size else 0.


def inventory(obs, outlines=None):
    goal = obs['goal']
    camera = perception._side_camera(goal['right'], goal['wrist'])
    current = decode(obs['images']['right']).astype(np.int16)
    reference = decode(goal['right']).astype(np.int16)
    left = _change(decode(obs['images']['left']).astype(np.int16),
                   decode(goal['left']).astype(np.int16))
    neutral = (current.mean(2) > 110) & (np.ptp(current, axis=2) < 44)
    changed = _change(current, reference)
    candidates = []
    # Differencing can separate a leaning part from the fixture. The full mask
    # includes stationary decoys, which must participate in relative selectors.
    for mask in (neutral & changed, neutral & ~fixture(current)):
        for pixels in perception._components(mask, 48):
            points = on_plane(pixels, camera, TABLE_Z + .016)[:, :2]
            xy = points.mean(0)
            if not (.34 < xy[0] < 1.02 and -.64 < xy[1] < .28):
                continue
            width, length = footprint(points)
            if not (.011 < width < .10 and .024 < length < .16):
                continue
            error, kind, size, xy = classify(pixels, camera, outlines)
            if error > 4. or any(np.linalg.norm(row.xy - xy) < .024 for row in candidates):
                continue
            fraction = changed[pixels[:, 1], pixels[:, 0]].mean()
            candidates.append(Candidate(kind, size, xy, length, float(fraction),
                                        left_support(left, xy), error, pixels))
    return candidates, camera

NUT_MM={12:(18,10.8),16:(24,14.8),20:(30,18),24:(36,21.5),30:(46,25.6),36:(55,31)}

def tray_from_registration(wrist):
    registered = perception._fixture(wrist)
    if registered is None:
        return None
    origin, yaw = registered
    return origin + rz(yaw)[:2, :2] @ [-.0735, 0], yaw + np.pi / 2


@lru_cache(maxsize=1)
def kit_models():
    rows = list(models())
    verts, poses, headings, heights = perception._templates("nut")
    for size, (width, height) in NUT_MM.items():
        if size == 30:
            continue
        # On-edge templates have the local thickness axis in the table plane.
        # For a flat nut, thickness is vertical and across-flats is horizontal.
        flat = poses == "lying"
        scaled = verts.copy() * (width / 46)
        scaled[flat, :, 2] = verts[flat, :, 2] * (height / 25.6)
        axes = np.column_stack((np.cos(headings[~flat]), np.sin(headings[~flat]),
                                np.zeros(sum(~flat))))
        axial = (verts[~flat] * axes[:, None, :]).sum(2)[:, :, None] * axes[:, None, :]
        scaled[~flat] += axial * (height / 25.6 - width / 46)
        z = TABLE_Z + (heights - TABLE_Z) * np.where(flat, height / 25.6, width / 46)
        rows.append(("nut", size, scaled[::3], z[::3]))
    return tuple(rows)

WASHER_TOP=TABLE_Z+.005

def side_washer(current, goal):
    current_i = current.astype(np.int16)
    change = current_i.mean(axis=2) - goal.astype(np.int16).mean(axis=2)
    near = cv2.distanceTransform((~fixture(goal)).astype(np.uint8), cv2.DIST_L2, 3) < 215
    mask = (change > 22) & (np.ptp(current_i, axis=2) < 55) & near & ~fixture(goal)
    candidates = []
    for group in blobs(mask, 28):
        points = on_plane(group, __import__("kinematics").right_camera(), WASHER_TOP)[:, :2]
        span = np.ptp(points, axis=0)
        if np.all((.033 < span) & (span < .09)):
            centre = (points.min(axis=0) + points.max(axis=0)) / 2
            candidates.append((np.linalg.norm(span - .060), centre))
    return min(candidates, key=lambda x: x[0])[1] if candidates else None
