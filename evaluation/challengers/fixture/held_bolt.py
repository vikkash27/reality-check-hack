"""Estimate where the held M16x50 tip sits in the palm frame, from the wrist RGB image alone.

The wrist camera is bolted to the bracket, so its pose in the palm (`gripperframe`) frame is a
public CAD constant and a bolt clamped in the fingers is static in that image.

Geometry. The clamped shank lies in the plane between the pads (palm y ~ 0), and the camera
sits only 14 mm off that plane. A single image therefore fixes each visible point of the bolt
to a known ray but leaves its distance along that ray weakly observed (the shank's apparent
width moves by ~1 px per 10 mm and was measured to jitter by +-0.7 px). The estimator instead
measures three things that are crisp in this view: the shank centre line (palm y), the row
where the shank ends and the row of the head's chamfered top-face edge. Depth comes from the
empirical pivot of the clamp: after the turn, the shank axis of every development grasp passed
within 0.7 mm of one palm-frame point (`PIVOT_IN_PALM`). With the CAD distance from tip to
head top, the two rows and the pivot determine the tip.

Development score (88 post-turn frames, six seeds, constants refitted without the scored
seed): base-frame lateral tip error median 0.50 mm, p90 1.46 mm, max 2.47 mm; the median-fused
tracker stays below 1.2 mm. The pivot is a property of the teacher's grasps; recheck it with
held_bolt_evidence/ once the deployed controller's own grasps are recorded.

When the head row cannot be found, the tip ray is still measured and its depth comes from a
linear fit on the tip row (`method="tip_ray_prior"`, a few mm worse). When the shank itself is
not visible, `ok` is False and the published prior offset is returned so the caller can
decide; nothing silently replaces a failed fit.

Inputs: one wrist JPEG (base64 string, bytes or HxWx3 array, BGR or RGB). No simulator state.

Palm frame: +Z approach, +Y finger opening, +X completes the right-handed frame (the `ee_quat`
frame of docs/api.md). `axis_in_palm` is the unit shank direction pointing from the tip
towards the head, matching the development teacher's convention.
"""
from __future__ import annotations

import base64
from dataclasses import dataclass, field

import numpy as np

# Wrist camera in the palm frame: embodiment.WRIST_CAMERA_POS/XYAXES in tool_mount, which is the
# palm rotated by Rz(+90 deg) and offset 0.1314 m back along the approach axis.
_MOUNT = np.array([[0., -1., 0.], [1., 0., 0.], [0., 0., 1.]])
CAMERA_CENTRE = _MOUNT @ np.array([.0140, .1103, .0649 - .1314])
# Columns: image right, image up, optical forward.
CAMERA_AXES = _MOUNT @ np.array([[-1., 0., 0.], [0., .92388, -.38268], [0., .38268, .92388]])
FOCAL = 305.2  # cell.json: Gemini 335Lg factory fy at 640x360
CX, CY = 319.5, 179.5
WIDTH, HEIGHT = 640, 360

# bolt_m16x50.obj (public kit): thread crests reach 8.1-8.25 mm, the end chamfer 7.5 mm,
# hex head 24 mm across flats and 10 mm high, 50 mm from bearing face to tip.
SHANK_RADIUS = .0081
END_RADIUS = .0075
TOP_RIM = .0115  # chamfer circle on the head's top face
SHANK_LENGTH = .050
HEAD_HEIGHT = .010

# Calibrated on the development teacher's post-turn grasps (seeds 10000-10007, see
# held_bolt_evidence/). They seed the search and serve as the explicit fallback.
PRIOR_TIP_IN_PALM = np.array([.0475, .0006, .1232])
PRIOR_AXIS_IN_PALM = np.array([-.995, 0., .07])
PIVOT_IN_PALM = np.array([-.01242, .0006, .12684])
# Tip distance from the camera centre against the tip's image row (fallback depth model).
RAY_DEPTH = (.24350, -.000498)
# Modelled silhouette row minus measured step row (JPEG blur, chamfer and hex corners).
END_ROW_BIAS = 1.15
HEAD_ROW_BIAS = -1.14


def decode(image) -> np.ndarray:
    """HxWx3 uint8 array from a base64 JPEG string, raw bytes or an array (channel order kept)."""
    if isinstance(image, np.ndarray):
        return image
    data = base64.b64decode(image) if isinstance(image, str) else bytes(image)
    try:
        import cv2
        return cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    except ImportError:
        import io
        from PIL import Image
        return np.asarray(Image.open(io.BytesIO(data)).convert("RGB"))


def project(points: np.ndarray) -> np.ndarray:
    """Palm-frame points (...,3) to wrist pixels (...,2)."""
    cam = (np.asarray(points, float) - CAMERA_CENTRE) @ CAMERA_AXES
    return np.stack([CX + FOCAL * cam[..., 0] / cam[..., 2], CY - FOCAL * cam[..., 1] / cam[..., 2]], -1)


def ray(uv) -> np.ndarray:
    """Unit palm-frame ray directions through pixels (...,2)."""
    uv = np.asarray(uv, float)
    local = np.stack([(uv[..., 0] - CX) / FOCAL, (CY - uv[..., 1]) / FOCAL, np.ones(uv.shape[:-1])], -1)
    d = local @ CAMERA_AXES.T
    return d / np.linalg.norm(d, axis=-1, keepdims=True)


def palm_rotation(proprio: dict) -> np.ndarray:
    w, x, y, z = proprio["ee_quat"]
    k = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    return np.eye(3) + 2 * (w * k + k @ k)


@dataclass
class HeldBolt:
    tip_in_palm: np.ndarray
    axis_in_palm: np.ndarray
    ok: bool
    reason: str | None = None
    method: str = "prior"
    diagnostics: dict = field(default_factory=dict)

    def tip_base(self, proprio: dict) -> np.ndarray:
        """Tip in UR base_link using the simultaneous measured palm pose."""
        return np.asarray(proprio["ee_pos"], float) + palm_rotation(proprio) @ self.tip_in_palm

    def axis_base(self, proprio: dict) -> np.ndarray:
        return palm_rotation(proprio) @ self.axis_in_palm


def _fallback(reason: str, **diag) -> HeldBolt:
    return HeldBolt(PRIOR_TIP_IN_PALM.copy(), PRIOR_AXIS_IN_PALM / np.linalg.norm(PRIOR_AXIS_IN_PALM),
                    False, reason, "prior", diag)


def _rim(direction: np.ndarray, radius: float) -> np.ndarray:
    e1 = np.cross(direction, [0., 1., 0.])
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(direction, e1)
    a = np.linspace(0, 2 * np.pi, 48, endpoint=False)
    return radius * (np.cos(a)[:, None] * e1 + np.sin(a)[:, None] * e2)


def lowest_row(centre: np.ndarray, direction: np.ndarray, radius: float) -> float:
    """Lowest image row of a disc perpendicular to `direction` (its silhouette edge in this view)."""
    return float(project(centre + _rim(direction, radius))[:, 1].max())


def _innermost(grad: np.ndarray, order: np.ndarray, floor: float = 6.) -> int | None:
    """First local gradient peak along `order` reaching half the window's strongest step.

    The finger pads abut the shank in this view, so the strongest step may be a pad boundary.
    Walking out from the shank centre, the first clear edge is the shank silhouette.
    """
    if len(order) == 0 or grad[order].max() < floor:
        return None
    level = max(floor, .5 * grad[order].max())
    for i in order:
        if grad[i] >= level and (i == 0 or grad[i] >= grad[i - 1]) and (i == len(grad) - 1 or grad[i] >= grad[i + 1]):
            return int(i)
    return int(order[np.argmax(grad[order])])


def _subpixel(profile: np.ndarray, i: int) -> float:
    if 0 < i < len(profile) - 1:
        a, b, c = profile[i - 1], profile[i], profile[i + 1]
        den = a - 2 * b + c
        if den < 0:
            return i + .5 * (a - c) / den
    return float(i)


def _robust_line(v: np.ndarray, u: np.ndarray, iters: int = 6) -> tuple[np.ndarray, np.ndarray]:
    """Fit u = a + b v with reweighting. Returns (coeffs, inlier mask)."""
    A = np.column_stack([np.ones_like(v), v])
    w = np.ones_like(u)
    for _ in range(iters):
        coef = np.linalg.lstsq(A * w[:, None], u * w, rcond=None)[0]
        r = np.abs(u - A @ coef)
        w = np.minimum(1., 1.5 * max(1.4826 * np.median(r), .35) / np.maximum(r, 1e-9))
    r = np.abs(u - A @ coef)
    return coef, r < max(3 * 1.4826 * np.median(r), 1.)


def _centre_line(rgb: np.ndarray, tip: np.ndarray, axis: np.ndarray):
    """Robust centre line u = a + b v of the shank between the predicted head and tip rows."""
    smooth = rgb.copy()
    smooth[1:-1] = (rgb[:-2] + rgb[1:-1] + rgb[2:]) / 3  # shank edges are near vertical
    tip_uv, head_uv = project(tip), project(tip + axis * SHANK_LENGTH)
    rows, left, right = [], [], []
    for v in range(max(int(np.ceil(head_uv[1] + 8)), 2), min(int(tip_uv[1] - 5), HEIGHT - 2)):
        f = (v - head_uv[1]) / (tip_uv[1] - head_uv[1])
        point = tip + axis * SHANK_LENGTH * (1 - f)
        half = FOCAL * SHANK_RADIUS / ((point - CAMERA_CENTRE) @ CAMERA_AXES[:, 2])
        uc = project(point)[0]
        lo, hi = int(uc - half - 9), int(uc + half + 10)
        if lo < 1 or hi > WIDTH - 2:
            continue
        # Colour, not grey: the cyan fixture behind the shank has nearly the shank's luminance.
        grad = np.linalg.norm(np.diff(smooth[v, lo:hi], axis=0), axis=1) / np.sqrt(3)  # between lo+i, lo+i+1
        centre, i = uc - lo - .5, np.arange(hi - lo - 1)
        il = _innermost(grad, np.flatnonzero((i < centre - half * .5) & (i > centre - half - 8))[::-1])
        ir = _innermost(grad, np.flatnonzero((i > centre + half * .5) & (i < centre + half + 8)))
        if il is None or ir is None:
            continue
        rows.append(v)
        left.append(lo + .5 + _subpixel(grad, il))
        right.append(lo + .5 + _subpixel(grad, ir))
    if len(rows) < 10:
        return None
    rows, mid, width = np.array(rows, float), (np.array(left) + right) / 2, np.subtract(right, left)
    coef, keep = _robust_line(rows, mid)
    if keep.sum() < 8:
        return None
    coef, _ = _robust_line(rows[keep], mid[keep])
    return coef, {"rows": int(keep.sum()), "width_px": float(np.median(width[keep])),
                  "centre_residual_px": float(np.median(np.abs(mid[keep] - coef[0] - coef[1] * rows[keep])))}, \
        (float(rows[keep].min()), float(rows[keep].max()))


def _band(img: np.ndarray, coef: np.ndarray, rows: np.ndarray, half: int) -> np.ndarray | None:
    out = []
    for v in rows:
        u = int(round(coef[0] + coef[1] * v))
        if not (half <= u < WIDTH - half and 0 <= v < HEIGHT):
            return None
        out.append(img[v, u - half:u + half + 1])
    return np.array(out, np.float32)  # rows x columns x 3


def _shank_end(img: np.ndarray, coef: np.ndarray, inside: tuple[float, float], half: int = 3):
    """Row where the shank ends below the measured shank rows; (row, strength) or None.

    Thread grooves darken single rows, while the background beyond the end differs for several
    rows in a row; the first such run marks the end, refined to the steepest change near it.
    """
    top, bottom = int(inside[0]), int(inside[1])
    rows = np.arange(top, min(bottom + 40, HEIGHT - 1))
    band = _band(img, coef, rows, half)
    if band is None or bottom - top < 10:
        return None
    mean = band.mean(1)
    shank = np.median(mean[:bottom - top], 0)
    dev = np.linalg.norm(mean - shank, axis=1)
    tau = max(18., 3 * np.median(dev[:bottom - top]))
    for j in range(bottom - top - 4, len(rows) - 3):
        if (dev[j:j + 3] > tau).all():
            step = np.linalg.norm(mean[2:] - mean[:-2], axis=1) / 2  # step[k] centred on rows[k+1]
            lo = max(j - 3, 0)
            k = lo + int(np.argmax(step[lo:j + 1]))
            return float(rows[0] + 1 + _subpixel(step, k)), float(step[k])
    return None


def _head_top_row(img: np.ndarray, coef: np.ndarray, end_v: float, half: int = 4):
    """Row of the head's top-face silhouette above the shank; (row, strength) or None.

    Walking up the centre line from inside the threaded shank, the first run of flat rows is a
    hex side face. The strongest colour step just above it is the chamfered top face's lower
    edge, a circle in the CAD, so its image row does not depend on the hex's roll.
    """
    # The shank spans 55-65 px in every post-turn grasp seen; search 40-90 px above its end.
    v_hi, v_lo = int(end_v) - 40, max(int(end_v) - 110, 2)
    if v_hi - v_lo < 20:
        return None
    rows = np.arange(v_lo, v_hi + 1)
    band = _band(img, coef, rows, half)
    if band is None:
        return None
    mean = band.mean(1)
    texture = np.abs(np.diff(band.mean(2), axis=0)).mean(1)  # texture[j]: rows[j] vs rows[j+1]
    bearing = None
    for j in range(len(texture) - 1, 4, -1):
        run = texture[j - 4:j + 1]
        if np.median(run) < 5 and run.max() < 9:
            bearing = j
            break
    if bearing is None or rows[bearing] < end_v - 90:
        return None
    step = np.linalg.norm(mean[2:] - mean[:-2], axis=1) / 2  # step[k] centred on rows[k+1]
    lo = max(bearing - 17, 0)
    k = lo + int(np.argmax(step[lo:bearing]))
    if step[k] < 25:
        return None
    return float(rows[0] + 1 + _subpixel(step, k)), float(step[k])


def _tip_at_depth(s: float, coef: np.ndarray, end_v: float, direction: np.ndarray) -> np.ndarray:
    """Tip at distance s from the camera whose end-face silhouette reaches row end_v."""
    v = end_v - 5.
    for _ in range(4):
        tip = CAMERA_CENTRE + s * ray(np.array([coef[0] + coef[1] * v, v]))
        v -= lowest_row(tip, direction, END_RADIUS) - end_v
    return CAMERA_CENTRE + s * ray(np.array([coef[0] + coef[1] * v, v]))


def _pivot_pose(s: float, coef: np.ndarray, end_v: float):
    """Tip and tip-ward axis at depth s, with the axis through the clamp pivot."""
    direction = -PRIOR_AXIS_IN_PALM / np.linalg.norm(PRIOR_AXIS_IN_PALM)
    for _ in range(3):
        tip = _tip_at_depth(s, coef, end_v, direction)
        pivot = np.array([PIVOT_IN_PALM[0], tip[1], PIVOT_IN_PALM[2]])
        direction = (tip - pivot) / np.linalg.norm(tip - pivot)
    return tip, direction


def _head_row_at(s: float, coef: np.ndarray, end_v: float) -> float:
    tip, d = _pivot_pose(s, coef, end_v)
    return head_top_row(tip, -d)


def head_top_row(tip: np.ndarray, axis: np.ndarray) -> float:
    """Modelled image row of the head top face's lower silhouette (axis points to the head)."""
    return lowest_row(tip + axis * (SHANK_LENGTH + HEAD_HEIGHT), axis, TOP_RIM)


def solve_depth(coef: np.ndarray, end_v: float, head_v: float) -> float | None:
    """Camera-to-tip distance at which the pivot model reproduces the observed head row."""
    grid = np.arange(.205, .295, .002)
    err = np.array([_head_row_at(s, coef, end_v) - head_v for s in grid])
    flips = np.flatnonzero(np.sign(err[:-1]) != np.sign(err[1:]))
    if not len(flips):
        return None
    k = flips[np.argmin(np.abs(grid[flips] - .245))]
    lo, hi, elo = grid[k], grid[k + 1], err[k]
    for _ in range(25):
        mid = (lo + hi) / 2
        emid = _head_row_at(mid, coef, end_v) - head_v
        if np.sign(emid) == np.sign(elo):
            lo, elo = mid, emid
        else:
            hi = mid
    return (lo + hi) / 2


def estimate(wrist_image, prior_tip: np.ndarray | None = None, prior_axis: np.ndarray | None = None) -> HeldBolt:
    """Fit the held shank in one wrist frame. `ok` False means the prior offset is returned."""
    img = decode(wrist_image)
    if img is None or img.shape[:2] != (HEIGHT, WIDTH):
        return _fallback("bad_wrist_image")
    tip = np.asarray(PRIOR_TIP_IN_PALM if prior_tip is None else prior_tip, float)
    axis = np.asarray(PRIOR_AXIS_IN_PALM if prior_axis is None else prior_axis, float)
    axis = axis / np.linalg.norm(axis)
    rgb = img.astype(np.float32)
    diag: dict = {}
    method = None
    for _ in range(2):
        line = _centre_line(rgb, tip, axis)
        if line is None:
            return _fallback("shank_edges_not_visible", **diag)
        coef, diag, inside = line
        # Both searches start inside the measured shank so the first step reached is the bolt's.
        end = _shank_end(img, coef, inside)
        if end is None:
            return _fallback("shank_end_not_found", **diag)
        end_v = end[0] + END_ROW_BIAS
        head = _head_top_row(img, coef, end[0])
        s = solve_depth(coef, end_v, head[0] + HEAD_ROW_BIAS) if head is not None else None
        if s is not None:
            tip, d = _pivot_pose(s, coef, end_v)
            method = "head_and_pivot"
        else:
            d = -axis
            for _ in range(3):
                v_tip = project(tip)[1]
                tip = _tip_at_depth(RAY_DEPTH[0] + RAY_DEPTH[1] * (v_tip - 280), coef, end_v, d)
            method = "tip_ray_prior"
        axis = -d
        diag.update(end_v=float(end_v), end_step=end[1], head_v=None if head is None else float(head[0]),
                    head_step=None if head is None else head[1], depth_m=float(np.linalg.norm(tip - CAMERA_CENTRE)),
                    tip_uv=project(tip).round(2).tolist())
    if not (.025 < tip[0] < .075 and abs(tip[1]) < .02 and .09 < tip[2] < .16 and axis[0] < -.85):
        return _fallback("fit_outside_grasp_envelope", fit_tip=tip.tolist(), **diag)
    return HeldBolt(tip, axis, True, None, method, diag)


def tip_at_height(fit: HeldBolt, proprio: dict, tip_z: float) -> np.ndarray:
    """Re-solve the tip on its measured ray given an independently known base-frame tip height.

    Use after a touch-off on the board top (tip_z = top face) to remove the residual depth error.
    """
    rot, palm = palm_rotation(proprio), np.asarray(proprio["ee_pos"], float)
    origin, direction = palm + rot @ CAMERA_CENTRE, rot @ (fit.tip_in_palm - CAMERA_CENTRE)
    if abs(direction[2]) < 1e-6:
        return fit.tip_in_palm.copy()
    point = origin + direction * (tip_z - origin[2]) / direction[2]
    return rot.T @ (point - palm)


class HeldBoltTracker:
    """Median-fuse per-frame palm-frame fits while the gripper stays closed on the bolt."""

    def __init__(self, window: int = 9):
        self.window = window
        self.fits: list[HeldBolt] = []

    def reset(self):
        self.fits.clear()

    def update(self, obs: dict) -> HeldBolt:
        prior = np.median([f.tip_in_palm for f in self.fits], 0) if self.fits else None
        fit = estimate(obs["images"]["wrist"], prior)
        if fit.ok:
            self.fits = (self.fits + [fit])[-self.window:]
        if not self.fits:
            return fit
        best = [f for f in self.fits if f.method == "head_and_pivot"] or self.fits
        axis = np.median([f.axis_in_palm for f in best], 0)
        return HeldBolt(np.median([f.tip_in_palm for f in best], 0), axis / np.linalg.norm(axis), True, None,
                        best[-1].method, {**fit.diagnostics, "fused": len(best), "frame_ok": fit.ok})


def xy_correction(fit: HeldBolt, proprio: dict, assumed_tip_in_palm=PRIOR_TIP_IN_PALM) -> np.ndarray:
    """Base-frame XY to add to a palm goal planned with `assumed_tip_in_palm` so the fitted tip lands there."""
    rot = palm_rotation(proprio)
    return (rot @ (np.asarray(assumed_tip_in_palm, float) - fit.tip_in_palm))[:2]
