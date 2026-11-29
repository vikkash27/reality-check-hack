"""Observation-only move executor for trained part masks and fixture landmarks."""

from __future__ import annotations

import math
from dataclasses import dataclass

import cv2
import numpy as np
from kinematics import TABLE_Z, arm, rx, rz, wrist_camera

from .flat_tilt import fit_flat_tilt
from .goal_assignment import _localize
from .nut_rim import SEATED_NUTS, flat_nut_rim
from .safety import LOWER, UPPER, safe
from .servo import RetryBudget, fixture_to_base, mask_center

# Dimensions in metres from the published hardware manifest. Pose is fitted
# for each observed instance. Bolt length includes the head.
BOLTS = {
    "bolt_m16x50": (0.060, 0.010, 0.008, 0.012),
    "bolt_m24x70": (0.085, 0.015, 0.012, 0.018),
    "bolt_m30x100": (0.1187, 0.0187, 0.015, 0.023),
}
FLAT_PARTS = {
    "nut_m12": (0.0108, 0.009, 0.006),
    "nut_m16": (0.0148, 0.012, 0.008),
    "nut_m20": (0.0180, 0.015, 0.010),
    **SEATED_NUTS,
    "washer_m12": (0.0025, 0.012, 0.0065),
    "washer_m16": (0.0030, 0.015, 0.0085),
    "washer_m20": (0.0030, 0.0185, 0.0105),
    "washer_m33": (0.0050, 0.030, 0.017),
}
SEAT_KPT = {
    "bore_m16": 4,
    "bore_m24": 5,
    "bore_m30": 6,
    "hex_m24": 7,
    "hex_m30": 8,
    "hex_m36": 9,
}
POCKET_DEPTH = {"hex_m24": 0.010, "hex_m30": 0.013, "hex_m36": 0.015}
BLOCK_HEIGHT = 0.115
TRAY_WALL_HEIGHT = 0.022
TRAY_INNER = np.array([[-0.121, -0.111], [-0.026, 0.111]])
TRAY_CORNERS = np.column_stack(
    (TRAY_INNER[[0, 1, 1, 0], 0], TRAY_INNER[[0, 0, 1, 1], 1])
)
PAD_CENTER = 0.1146
PAD_TIP = 0.133
UP = np.array([0.0, 0.0, 1.0])
CENTER_PIXEL = np.array([319.5, 179.5])
FINAL_SERVO = 0.030
STOP_STEP = 1040
HOLDING_STAGES = frozenset(("lift", "carry", "align", "insert", "release", "recover"))
LIMITS = {
    "localize": 42,
    "approach": 100,
    "descend": 180,
    "close": 32,
    "lift": 78,
    "carry": 112,
    "align": 96,
    "insert": 100,
    "release": 36,
    "retreat": 70,
    "verify": 48,
    "recover": 70,
}


FINAL_PLACEMENT_STAGES = {
    "final_lift",
    "final_observe",
    "final_align",
    "final_search",
    "final_best",
}


def _placement_spiral(radius=3):
    """A 1 mm-pitch square spiral bounded by ±3 mm on each axis."""
    points = [(0, 0)]
    x = y = 0
    direction = ((1, 0), (0, 1), (-1, 0), (0, -1))
    run = 1
    turn = 0
    while len(points) < (2 * radius + 1) ** 2:
        for _ in range(2):
            dx, dy = direction[turn % 4]
            for _ in range(run):
                x, y = x + dx, y + dy
                if max(abs(x), abs(y)) <= radius:
                    points.append((x, y))
            turn += 1
        run += 1
    return np.asarray(points, dtype=float) * 0.001


def _insertion_search(index):
    """Four turns with 1 mm radial pitch, 12 samples per turn."""
    theta = math.tau * min(max(index, 0), 48) / 12.0
    radius = 0.001 * theta / math.tau
    return radius * np.array([math.cos(theta), math.sin(theta)])


def _insertion_command(command, measured_z, goal, rotation, count, cap, measured_q=None):
    """Limit target travel at 20 Hz and unload measured downward tracking error."""
    pos, actual_rotation, _ = arm(command)
    lag = float(measured_z - pos[2])
    joint_contact = False
    if measured_q is not None:
        measured_q = np.asarray(measured_q, dtype=float)
        if measured_q.shape == (6,) and np.isfinite(measured_q).all():
            joint_lag = float(np.max(abs(command - measured_q)))
            measured_fk = arm(measured_q)[0]
            joint_contact = joint_lag > 0.04 and measured_fk[2] - pos[2] > 0.001
    unloading = (lag > 0.003 or joint_contact) and goal[2] <= measured_z
    if unloading:
        # Use the previous commanded pose as the origin. Keeping XY and rotation
        # fixed avoids sweeping the held part sideways while pressure builds.
        goal = pos + UP * min(0.002, max(0.0005, 0.5 * lag))
        rotation = actual_rotation
    target = _pose_command(command, goal, rotation, count, cap)
    delta = (target - command) / count
    for _ in range(8):
        previous = pos
        for step in range(1, count + 1):
            following = arm(command + step * delta)[0]
            travel = np.linalg.norm(following - previous)
            if travel > 0.0025 or (unloading and following[2] < previous[2] - 1e-9):
                break
            previous = following
        else:
            return command + count * delta
        delta *= 0.5
    return command.copy()


def _chunk(increment, grip, count):
    action = {
        "type": "joint_delta",
        "values": increment.tolist(),
        "gripper": float(grip),
    }
    return {"type": "action_chunk", "actions": [action for _ in range(count)]}


def _unit(vector):
    return vector / max(1e-8, np.linalg.norm(vector))


def _angle(vector):
    return math.atan2(vector[1], vector[0])


def _equivalent(angle, reference, period):
    return reference + (angle - reference + period / 2) % period - period / 2


def _rotation(proprio):
    w, x, y, z = proprio["ee_quat"]
    skew = np.array([[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]])
    return np.eye(3) + 2 * (w * skew + skew @ skew)


def _axis_rotation(local_axis, world_axis, preferred):
    """Set a held part's axis and keep the closest roll to the preferred palm."""
    reference = _unit(preferred @ local_axis)
    cross = np.cross(reference, world_axis)
    dot = np.clip(reference @ world_axis, -1.0, 1.0)
    if dot < -0.999:
        cross = _unit(np.cross(reference, preferred[:, 1]))
        if np.linalg.norm(cross) < 0.5:
            cross = _unit(np.cross(reference, preferred[:, 0]))
        return cv2.Rodrigues(cross * math.pi)[0] @ preferred
    return cv2.Rodrigues(_unit(cross) * math.acos(dot))[0] @ preferred


@dataclass(frozen=True)
class Camera:
    eye: np.ndarray
    axes: np.ndarray  # right, down, forward in base
    focal: float

    def pixels(self, xyz):
        xyz_camera = (xyz - self.eye) @ self.axes
        return CENTER_PIXEL + self.focal * xyz_camera[..., :2] / np.maximum(
            xyz_camera[..., 2:3], 1e-5
        )

    def unproject(self, uv, z):
        direction = np.r_[(uv - CENTER_PIXEL) / self.focal, 1.0] @ self.axes.T
        if abs(direction[2]) < 1e-4:
            return None
        distance = (z - self.eye[2]) / direction[2]
        return self.eye + distance * direction if distance > 0.0 else None


def _camera(role, view, registration, proprio):
    if role == "wrist":
        eye, axes, focal = wrist_camera(proprio)
        return Camera(eye, axes @ np.diag([1.0, -1.0, 1.0]), focal)
    measured = view.get("camera_from_fixture")
    if measured is None:
        return None
    rotation, translation = registration
    axes = rotation @ np.asarray(measured["rotation"]).T
    eye = translation - axes @ np.asarray(measured["translation"])
    return Camera(eye, axes, measured["focal"])


def _find(view, camera, name, prior, radius):
    """Track a particular mask by projected identity. Reject unresolved duplicates."""
    expected = camera.pixels(prior)
    depth = (prior - camera.eye) @ camera.axes[:, 2]
    if depth <= 0.05:
        return None
    gate = max(10.0, radius * camera.focal / depth)
    candidates = []
    for detection in view.get("detections", ()):
        if detection["class_name"] != name:
            continue
        center = mask_center(detection)
        if center is None:
            continue
        separation = np.linalg.norm(expected - center)
        if separation < gate:
            candidates.append((separation, center, detection))
    candidates.sort(key=lambda entry: entry[0])
    if not candidates or (
        len(candidates) > 1 and candidates[1][0] - candidates[0][0] < 5.0
    ):
        return None
    return candidates[0][1:]


@dataclass(frozen=True)
class PartPose:
    center: np.ndarray
    axis: np.ndarray
    mode: str
    yaw: float | None = None


def _outline(mask):
    contours, _ = cv2.findContours(
        np.asarray(mask, dtype=np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    if not contours:
        return None
    return max(contours, key=cv2.contourArea)[:, 0, :].astype(float)


def _flat_pose(name, prior, matches):
    thickness, radius, _ = FLAT_PARTS[name]
    if abs(prior[2] - TABLE_Z) < 0.035:
        prior = np.r_[prior[:2], TABLE_Z + thickness / 2]
    estimates = []
    for camera, uv, det in matches:
        contour = _outline(det["mask"])
        if contour is None:
            continue
        height = prior[2] + thickness / 2
        projected = camera.unproject(uv, height)
        if projected is None or np.linalg.norm(projected - prior) > 0.046:
            continue
        weight = max(0.1, abs(camera.axes[2, 2])) * det["confidence"]
        yaw = None
        if name.startswith("nut_") and abs(camera.axes[2, 2]) > 0.45:
            points = [camera.unproject(p, height) for p in contour]
            if all(p is not None for p in points):
                points = np.asarray(points)[:, :2]
                angles = np.linspace(0, math.pi / 3, 40, endpoint=False)
                headings = angles[:, None] + np.arange(6) * math.pi / 3
                normals = np.stack((np.cos(headings), np.sin(headings)), axis=-1)
                support = np.einsum("nd,akd->akn", points - projected[:2], normals).max(
                    2
                )
                cost = np.linalg.norm(
                    (support[:, :3] + support[:, 3:]) / 2 - radius, axis=1
                )
                if cost.min() < 0.006:
                    yaw = float(angles[cost.argmin()])
        estimates.append((projected[:2], weight, yaw))
    if not estimates:
        return None
    xy = np.average(
        [entry[0] for entry in estimates],
        axis=0,
        weights=[entry[1] for entry in estimates],
    )
    yaw = next(
        (
            entry[2]
            for entry in sorted(estimates, key=lambda e: -e[1])
            if entry[2] is not None
        ),
        None,
    )
    return PartPose(np.r_[xy, prior[2]], UP, "flat", yaw)


def _bolt_points(shape, axes):
    """Sample the head and shaft rings of each posed bolt."""
    length, head_height, shank_radius, head_radius = shape
    guesses = np.asarray(axes).reshape(-1, 3)
    u = np.cross(guesses, np.where(abs(guesses[:, 2:3]) > 0.85, [1.0, 0.0, 0.0], UP))
    u /= np.linalg.norm(u, axis=1)[:, None]
    v = np.cross(guesses, u)
    angles = np.arange(8) * math.pi / 4
    ring = (
        u[:, None, :] * np.cos(angles)[None, :, None]
        + v[:, None, :] * np.sin(angles)[None, :, None]
    )
    longitudinal = np.array(
        [-length / 2, length / 2 - head_height, length / 2 - head_height, length / 2]
    )
    radius = np.array([shank_radius, shank_radius, head_radius, head_radius])
    return (
        guesses[:, None, None, :] * longitudinal[None, :, None, None]
        + ring[:, None, :, :] * radius[None, :, None, None]
    ).reshape(-1, 32, 3)


def _head_taper(shape, center, axis, matches):
    """Use the wider head-end mask, with foreshortened views downweighted."""
    votes = []
    for camera, _, detection in matches:
        ends = camera.pixels(center + np.array([-0.5, 0.5])[:, None] * shape[0] * axis)
        direction = ends[1] - ends[0]
        length = np.linalg.norm(direction)
        if length < 12.0:
            continue
        direction /= length
        y, x = np.nonzero(detection["mask"])
        x, y = x.astype(float), y.astype(float)
        longitudinal = (x - ends[0, 0]) * direction[0] + (y - ends[0, 1]) * direction[1]
        transverse = -x * direction[1] + y * direction[0]
        indices = np.argsort(longitudinal)
        start, end = int(len(indices) * 0.02), int(len(indices) * 0.98)
        lo, hi = longitudinal[indices[[start, end]]]
        norm = (longitudinal - lo) / max(hi - lo, 1.0)
        widths = []
        for low, high in ((0.06, 0.31), (0.69, 0.94)):
            edge = transverse[(norm > low) & (norm < high)]
            if len(edge) < 6:
                break
            widths.append(np.percentile(edge, 96) - np.percentile(edge, 4))
        if len(widths) == 2 and max(widths) > 1.0:
            vote = (widths[1] - widths[0]) / max(widths)
            votes.append(vote)
    return float(np.median(votes)) if votes else 0.0


def _bolt_silhouette_center(camera, shape, center, axis):
    """Centroid of the projected union of the conservative shaft and head."""
    pixels = camera.pixels(_bolt_points(shape, [axis])[0] + center)
    shaft = cv2.convexHull(np.asarray(pixels[:16], dtype=np.float32))
    head = cv2.convexHull(np.asarray(pixels[16:], dtype=np.float32))
    _, overlap = cv2.intersectConvexConvex(shaft, head)
    shaft_moments = cv2.moments(shaft)
    head_moments = cv2.moments(head)
    overlap_moments = cv2.moments(overlap) if overlap is not None else {}
    moments = np.array(
        [
            shaft_moments[k] + head_moments[k] - overlap_moments.get(k, 0.0)
            for k in ("m00", "m10", "m01")
        ]
    )
    return moments[1:] / moments[0] if moments[0] > 1.0 else camera.pixels(center)


def _bolt_pose(name, prior, matches):
    shape = BOLTS[name]
    features = []
    for camera, uv, det in matches:
        outline = _outline(det["mask"])
        if (
            outline is None
            or len(outline) < 5
            or np.any(outline.min(0) < 2)
            or np.any(outline.max(0) > [637, 357])
        ):
            continue
        _, basis = np.linalg.eigh(np.cov(outline.T))
        points = (outline - uv) @ basis
        observed = np.r_[points.min(0), points.max(0)]
        features.append(
            (camera, uv, basis, observed, max(12.0, np.ptp(points, axis=0).max()))
        )
    if len(features) < 2:
        return None

    def score(positions, axes):
        shape_points = _bolt_points(shape, axes) + positions[:, None, :]
        error = np.zeros(len(axes))
        for camera, uv, basis, observed, scale in features:
            points = (camera.pixels(shape_points) - uv) @ basis
            spans = np.concatenate((points.min(1), points.max(1)), axis=1)
            # Centroid/triangulation biases are largest along the long silhouette.
            error += np.minimum(np.abs(spans - observed) / scale, 0.5).mean(1)
        error /= len(features)
        error += 4.0 * np.maximum(0.0, TABLE_Z - shape_points[:, :, 2].min(1))
        error += 0.4 * np.linalg.norm(positions - prior, axis=1)
        return error

    # One signed, directed axis from shank tip toward head. Full azimuth search
    # distinguishes up, down, horizontal and leaning starts without task IDs.
    yaw = np.arange(24) * math.pi / 12
    pitch = np.deg2rad(
        [-80, -70, -60, -50, -40, -30, -20, -10, 0, 10, 20, 30, 40, 50, 60, 70, 80]
    )
    az, el = np.meshgrid(yaw, pitch)
    axes = np.column_stack(
        (
            np.cos(az.ravel()) * np.cos(el.ravel()),
            np.sin(az.ravel()) * np.cos(el.ravel()),
            np.sin(el.ravel()),
        )
    )
    axes = np.vstack((axes, UP, -UP))
    positions = np.broadcast_to(prior, axes.shape)
    initial = score(positions, axes)
    best_axis = axes[np.argsort(initial)[:8]]
    shift = np.array(np.meshgrid(*[[-0.015, 0.0, 0.015]] * 3)).reshape(3, -1).T
    positions = np.tile(prior + shift, (len(best_axis), 1))
    axes = np.repeat(best_axis, len(shift), axis=0)
    errors = score(positions, axes)
    i = int(errors.argmin())
    if errors[i] > 0.17:
        return None
    center, axis = positions[i], axes[i]
    # Extents locate an unoriented line. Area along the learned silhouette
    # disambiguates the signed head end even when those extents are symmetric.
    taper = _head_taper(shape, center, axis, matches)
    if taper < -0.08:
        axis = -axis
    offsets = (
        np.array(np.meshgrid(*[[-0.009, -0.0045, 0.0, 0.0045, 0.009]] * 3))
        .reshape(3, -1)
        .T
    )
    refined = center + offsets
    refine_scores = score(refined, np.broadcast_to(axis, refined.shape))
    center = refined[int(refine_scores.argmin())]
    mode = "side" if abs(axis[2]) < 0.32 else "leaning"
    if abs(axis[2]) > 0.96:
        mode = "upright"
    return PartPose(center, axis, mode)


def _matches(views, registration, proprio, name, prior, radius):
    matches = []
    for role, view in views.items():
        camera = _camera(role, view, registration, proprio)
        if camera is not None:
            match = _find(view, camera, name, prior, radius)
            if match is not None:
                matches.append((camera, *match))
    return matches


def _observe(views, registration, proprio, name, prior):
    radius = max(0.049, BOLTS[name][0] * 0.67) if name in BOLTS else 0.048
    matches = _matches(views, registration, proprio, name, prior, radius)
    if name in BOLTS:
        return _bolt_pose(name, prior, matches)
    return _flat_pose(name, prior, matches)


def _grasp(name, pose, heading, attempt):
    if name not in BOLTS:
        half = FLAT_PARTS[name][0] / 2
        if pose.yaw is not None:
            heading = _equivalent(pose.yaw - math.pi / 2, heading, math.pi / 3)
        return pose.center + UP * min(0.003, half), rz(heading) @ rx(math.pi)
    length, head_height, _, _ = BOLTS[name]
    if pose.mode == "upright":
        # Standing on its head: grip the accessible upper shank. The subsequent
        # lay-down and observation make a head-side grasp possible for insertion.
        fraction = -0.25 if pose.axis[2] < 0 else 0.30
        grasp = pose.center + pose.axis * length * fraction
    else:
        horizontal = _unit(pose.axis - UP * pose.axis[2])
        heading = _equivalent(_angle(horizontal), heading, math.pi)
        grasp = pose.center + pose.axis * (
            length / 2 - head_height * (1.4 + 0.35 * attempt)
        )
    return grasp, rz(heading) @ rx(math.pi)


def _pose_command(command, xyz, rotation, count, cap):
    pos, actual, jacobian = arm(command)
    residual = np.r_[xyz - pos, cv2.Rodrigues(rotation @ actual.T)[0].ravel()]
    delta = jacobian.T @ np.linalg.solve(
        jacobian @ jacobian.T + 0.0008 * np.eye(6), residual
    )
    scaled = delta / max(count, np.max(np.abs(delta)) / cap)
    return np.clip(command + count * scaled, LOWER, UPPER)


def _pose_solution(start, xyz, rotation):
    """Test one continuous IK branch with the same kinematics as the controller."""
    q = start.copy()
    for _ in range(30):
        pos, actual, _ = arm(q)
        error = np.linalg.norm(cv2.Rodrigues(rotation @ actual.T)[0])
        if np.linalg.norm(xyz - pos) < 0.005 and error < 0.075:
            return q if safe(q, q) else None
        candidate = _pose_command(q, xyz, rotation, 8, 0.035)
        if np.linalg.norm(candidate - q) < 1e-5:
            break
        q = candidate
    return None


def _insertion_yaw(command, release, held, nominal, clearance, avoid=None):
    """Pick a reachable yaw for a vertical bolt while preserving its insertion axis."""
    feasible = []
    for turn in (
        0.0,
        math.pi / 4,
        -math.pi / 4,
        math.pi / 2,
        -math.pi / 2,
        3 * math.pi / 4,
        -3 * math.pi / 4,
        math.pi,
    ):
        if turn == avoid:
            continue
        rotation = rz(turn) @ nominal
        palm = release - rotation @ held
        high = palm.copy()
        high[2] = max(palm[2] + 0.065, clearance)
        q_high = _pose_solution(command, high, rotation)
        if q_high is None:
            continue
        # Trace the insertion branch through the servo standoff and approach,
        # where an equivalent endpoint can otherwise be reached via a wrist fold.
        q_path = [q_high]
        for distance in (0.046, 0.023, 0.0):
            nearer = _pose_solution(q_path[-1], palm + UP * distance, rotation)
            if nearer is None:
                break
            q_path.append(nearer)
        if len(q_path) < 4:
            continue
        path = np.asarray(q_path)
        travel = np.linalg.norm(q_high - command)
        travel += 0.35 * np.linalg.norm(np.diff(path, axis=0), axis=1).sum()
        wrist_margin = np.min(abs(np.sin(path[:, 4])))
        elbow_margin = np.min(path[:, 2]) - LOWER[2]
        travel += 0.55 / (wrist_margin + 0.07) + 0.14 / (elbow_margin + 0.07)
        feasible.append((travel, turn))
    return min(feasible)[1] if feasible else None


class GenericSkill:
    """One assigned pick/place, with live observations and a finite retry budget."""

    def __init__(self, assignment, step, commanded_q):
        self.assignment = assignment
        self.name = assignment.source_class
        self.kind = self.name.split("_")[0]
        self.seat = assignment.seat_name
        self.support = getattr(assignment, "support_class", None)
        if self.support is None and self.seat.startswith("on:"):
            self.support = self.seat.split(":", 1)[1]
        self.command = np.array(commanded_q, dtype=float)
        self.heading = _angle(arm(self.command)[1][:2, 0])
        self.stage = "localize"
        self.stage_step = int(step)
        self.done = self.failed = False
        self.reason = None
        self.grip = 1.0
        self.retry = RetryBudget(attempts=1, step_limit=STOP_STEP, reserve_steps=205)
        self.attempt = 0
        self.last_step = -1
        self.last_packet = None
        self.registration = None
        self.prior = None
        self.pose = None
        self.pickup_rim = None
        self.held = self.held_axis = None
        self.held_flat_direction = None
        self.insertion_yaw = None
        self.transport_replanned = False
        self.grasp = self.grasp_rotation = self.place_rotation = None
        self.place_center = self.seat_bias = None
        self.regrasp_target = None
        self.regrasped = False
        self.missing = 0
        self.confirmations = 0
        self.last_close_aperture = None
        self.table_witness = None
        self.pick_verify_step = None
        self.pick_verified = False
        self.placement_redos = 0
        self.placement_error_m = None
        self.placement_tilt_rad = None
        self.placement_observed = None
        self.release_expected_axis = None
        self.grasp_contradictions = 0
        self.last_evidence = None
        self.last_error_m = None
        self.last_held_error_m = None
        self.last_insert_z = None
        self.last_insert_progress_step = int(step)
        self.resumed_alignment = False
        self.observation_step = None
        self.descent_state = None
        self.final_state = None
        self.final_progress = None
        self.final_pending = False
        self.force_fresh_views = False
        self.final_counts = {"starts": 0, "cycles": 0, "releases": 0}
        self.part_release_step = None
        self.part_release_budget = None

    @property
    def contact_insertion(self):
        """Use compliance when threading a fixture seat or an observed bolt tip."""
        return self.seat.startswith(("bore_", "hex_")) or (
            self.seat.startswith("on:") and self.support in BOLTS
        )

    @property
    def needs_fresh_views(self):
        return (
            self.force_fresh_views
            or self.stage in FINAL_PLACEMENT_STAGES
            or self.stage in ("localize", "approach", "lift", "carry", "verify")
            or (self.resumed_alignment and self.stage in ("align", "insert"))
        )

    @property
    def needs_wrist_view(self):
        return self.needs_fresh_views or self.stage in ("descend", "align", "insert")

    def sync_command(self, target):
        self.command = np.array(target, dtype=float, copy=True)

    def recover_target(self, assignment, step):
        """Resume held-object transport after controller backoff, never re-pick it."""
        previous = self.assignment
        identity = lambda a: (
            a.source_class,
            a.seat_name,
            a.target_pose,
            a.support_class,
        )
        target = np.asarray(assignment.target_xyz, dtype=float)
        if (
            identity(assignment) != identity(previous)
            or target.shape != (3,)
            or not np.isfinite(target).all()
            or self.held is None
            or self.held_axis is None
            or self.pose is None
            or self.grip >= 0.8
        ):
            return False
        self.assignment = assignment
        self.resumed_alignment = True
        self.failed = self.done = False
        self.reason = "carried_target_retry"
        self.seat_bias = self.place_center = self.last_evidence = None
        self.last_error_m = self.last_held_error_m = None
        self.last_insert_z = None
        self.last_insert_progress_step = int(step)
        self.insertion_yaw = None
        self.transport_replanned = False
        self.confirmations = 0
        self.last_step, self.last_packet = -1, None
        if self.final_state is not None and not self.final_state["released"]:
            self._enter(self.final_state["phase"], int(step))
        else:
            self._enter("carry", int(step))
        return True

    def _enter(self, stage, step):
        self.stage, self.stage_step = stage, step
        self.missing = 0
        if stage == "close":
            self.last_close_aperture = None
            self.pickup_rim = None
        if stage == "descend":
            self.descent_state = None

    def _record_descent(self, proprio, step):
        reach = PAD_TIP - 0.002 if self.kind == "washer" else PAD_CENTER
        goal_z = float((self.grasp - self.grasp_rotation[:, 2] * reach)[2])
        palm_z = float(proprio["ee_pos"][2])
        remaining = max(0.0, palm_z - goal_z)
        if self.descent_state is None:
            self.descent_state = {
                "start_remaining_m": remaining,
                "best_remaining_m": remaining,
                "last_progress_step": int(step),
                # At the fixed 2 mm lead, a four-row packet can require ~0.4 mm
                # measured progress per step. Bound the extra time by400steps.
                "phase_limit_steps": min(
                    400, max(LIMITS["descend"], math.ceil(remaining / 0.0004) + 40)
                ),
            }
        state = self.descent_state
        if remaining <= state["best_remaining_m"] - 0.001:
            state["best_remaining_m"] = remaining
            state["last_progress_step"] = int(step)
        state.update(
            palm_z_m=palm_z,
            goal_palm_z_m=goal_z,
            remaining_m=remaining,
            observed_step=int(step),
        )
        return state

    def descent_telemetry(self):
        """Latest measured descent progress, suitable for the caller's trace."""
        if self.descent_state is None:
            return None
        state = dict(self.descent_state)
        state["active"] = self.stage == "descend"
        state["progress_age_steps"] = (
            state["observed_step"] - state["last_progress_step"]
        )
        return state

    def _hold(self, grip, count=6):
        self.grip = float(grip)
        return _chunk(np.zeros(6), self.grip, count)

    def _release_open(self):
        if self.kind != "bolt" or not self.contact_insertion:
            return self._hold(1.0, 4)
        openings = np.linspace(self.grip, min(1.0, self.grip + 0.25), 5)[1:]
        self.grip = float(openings[-1])
        return {"type": "action_chunk", "actions": [
            {"type": "joint_delta", "values": [0.0] * 6, "gripper": float(opening)}
            for opening in openings
        ]}

    def _fail(self, reason, step):
        self.reason = reason
        self.failed = True
        self._enter("failed", step)
        return self._hold(self.grip)

    def _motion(self, proprio, goal, rotation, grip, precision=False):
        count, cap = (4, 0.009) if precision else (10, 0.024)
        measured = np.asarray(proprio["ee_pos"])
        if precision:
            planned = arm(self.command)[0]
            waypoint = goal + np.clip(planned - measured, -0.006, 0.006)
        else:
            waypoint = goal
        if self.stage == "insert" and self.contact_insertion:
            target = _insertion_command(self.command, measured[2], waypoint, rotation, count, cap, proprio.get("joint_pos"))
        else:
            target = _pose_command(self.command, waypoint, rotation, count, cap)
        delta = (target - self.command) / count
        self.command = target
        self.grip = float(grip)
        return _chunk(delta, self.grip, count)

    def _near(self, proprio, xyz, rotation, tolerance=0.010, angular=0.15):
        return (
            np.linalg.norm(np.asarray(proprio["ee_pos"]) - xyz) < tolerance
            and np.linalg.norm(cv2.Rodrigues(rotation @ _rotation(proprio).T)[0])
            < angular
        )

    def _source(self, views, proprio):
        pose = _observe(views, self.registration, proprio, self.name, self.prior)
        if self.name in SEATED_NUTS and pose is not None:
            wrist = views.get("wrist", {})
            image = wrist.get("bgr")
            if image is not None and self._wrist_view_usable(wrist, proprio):
                camera = _camera("wrist", wrist, self.registration, proprio)
                match = _find(wrist, camera, self.name, pose.center, 0.048)
                if match is not None:
                    fit = flat_nut_rim(image, camera, pose.center, self.name)
                    if fit is not None:
                        self.pickup_rim = PartPose(fit.center, UP, "flat", fit.yaw)
            # The table is stationary before closing. Preserve a supported
            # centre when approaching fingers occlude the rim in a later frame.
            if self.pickup_rim is not None:
                if np.linalg.norm(self.pickup_rim.center - pose.center) <= 0.03:
                    pose = self.pickup_rim
                else:
                    self.pickup_rim = None
        if pose is not None:
            self.pose = pose
            self.prior = pose.center.copy()
            self.grasp, self.grasp_rotation = _grasp(
                self.name, pose, self.heading, self.attempt
            )
        return pose is not None

    def _side_fallback_enabled(self):
        return self.resumed_alignment and self.stage in (
            {"align", "insert"} | FINAL_PLACEMENT_STAGES
        )

    def _source_still_on_table(self, obs, views):
        """Require the same visible tabletop flat part on two post-lift frames."""
        if (
            self.kind not in {"nut", "washer"}
            or self.stage not in {"lift", "carry"}
            or self.pose is None
            or self.held is None
            or self.grip >= 0.5
            or obs["proprio"]["gripper"] >= 0.15
        ):
            return None
        support_z = TABLE_Z + FLAT_PARTS[self.name][0] / 2
        if abs(self.pose.center[2] - support_z) > 0.02:
            return None
        proprio = obs["proprio"]
        predicted = np.asarray(proprio["ee_pos"]) + _rotation(proprio) @ self.held
        if predicted[2] - support_z < 0.060:
            return None
        step = int(obs["step"])
        current = {
            role: view
            for role, view in views.items()
            if view.get("observation_step") == step
            and view.get("camera_from_fixture") is not None
        }
        if len(current) < 2:
            return None
        part = _localize(current).get(self.name)
        if part is None or part.confidence < 0.60:
            self.table_witness = None
            return None
        rotation, translation = self.registration
        seen = rotation @ part.xyz + translation
        if (
            abs(seen[2] - support_z) > 0.025
            or np.linalg.norm(seen[:2] - self.pose.center[:2]) > 0.065
            or predicted[2] - seen[2] < 0.050
        ):
            self.table_witness = None
            return None
        previous = self.table_witness
        self.table_witness = (step, seen.copy())
        if (
            previous is None
            or not 0 < step - previous[0] <= 40
            or np.linalg.norm(seen - previous[1]) > 0.012
        ):
            return None
        return seen

    def _carried_pick_visible(self, obs, views):
        """Triangulated motion must agree with the measured gripper transport."""
        step = int(obs["step"])
        current = {
            role: view for role, view in views.items()
            if view.get("observation_step") == step
            and view.get("camera_from_fixture") is not None
        }
        if len(current) < 2:
            return False
        part = _localize(current).get(self.name)
        if part is None or part.confidence < 0.60:
            return False
        rotation, translation = self.registration
        seen = rotation @ part.xyz + translation
        proprio = obs["proprio"]
        predicted = np.asarray(proprio["ee_pos"]) + _rotation(proprio) @ self.held
        return (
            np.linalg.norm(seen - predicted) <= 0.025
            and np.linalg.norm(seen - self.pose.center) >= 0.035
        )

    def _side_view_current(self, view):
        return (
            self.observation_step is not None
            and view.get("observation_step") == self.observation_step
        )

    def _wrist_view_usable(self, view, proprio):
        stamp = view.get("observation_step")
        if stamp is None or stamp == self.observation_step:
            return True
        palm = np.asarray(view.get("observation_palm", ()), dtype=float)
        current = np.r_[proprio["ee_pos"], proprio["ee_quat"]]
        if palm.shape != (7,) or not np.isfinite(palm).all():
            return False
        # q and -q represent the same orientation; static pixels are usable
        # only when the measured camera/palm pose itself is still unchanged.
        return (
            np.allclose(palm[:3], current[:3], atol=1e-5, rtol=0)
            and min(
                np.linalg.norm(palm[3:] - current[3:]),
                np.linalg.norm(palm[3:] + current[3:]),
            )
            < 1e-4
        )

    def _held_error(self, role, view, proprio, expected, *, side=False):
        camera = _camera(role, view, self.registration, proprio)
        if camera is None:
            return None
        match = _find(view, camera, self.name, expected, 0.037)
        if match is None or (side and match[1]["confidence"] < 0.5):
            return None
        uv, _ = match
        expected_uv = camera.pixels(expected)
        if self.kind == "bolt":
            axis = _rotation(proprio) @ self.held_axis
            expected_uv = _bolt_silhouette_center(
                camera, BOLTS[self.name], expected, axis
            )
        observed = camera.unproject(uv, expected[2])
        projected = camera.unproject(expected_uv, expected[2])
        if observed is None or projected is None:
            return None
        error = observed - projected
        if not np.isfinite(error).all() or np.linalg.norm(error[:2]) > 0.035:
            return None
        return error, camera.eye

    def _learn_held(self, views, proprio):
        """Keep valid wrist feedback; recover occlusion using two current sides."""
        rotation, palm = _rotation(proprio), np.asarray(proprio["ee_pos"])
        expected = palm + rotation @ self.held
        wrist = views.get("wrist", {})
        result = (
            self._held_error("wrist", wrist, proprio, expected)
            if self._wrist_view_usable(wrist, proprio)
            else None
        )
        if result is not None:
            error = result[0]
        elif self._side_fallback_enabled():
            # Adapted from rc-success-multiview-servo; wrist-first behavior,
            # exact current-step provenance and independent baselines are stricter.
            estimates = []
            for role in ("left", "right"):
                view = views.get(role, {})
                if not self._side_view_current(view):
                    return False
                row = self._held_error(role, view, proprio, expected, side=True)
                if row is None:
                    return False
                estimates.append(row)
            if (
                np.linalg.norm(estimates[0][1] - estimates[1][1]) < 0.05
                or np.linalg.norm((estimates[0][0] - estimates[1][0])[:2]) > 0.006
            ):
                return False
            error = (estimates[0][0] + estimates[1][0]) / 2
        else:
            return False
        self.last_held_error_m = float(np.linalg.norm(error[:2]))
        local_update = rotation.T @ error
        local_update *= min(0.65, 0.002 / max(1e-7, np.linalg.norm(local_update)))
        self.held += local_update
        return True

    def _place_geometry(self):
        rotation, translation = self.registration
        target = rotation @ np.asarray(self.assignment.target_xyz) + translation
        tray_heading = _angle(rotation[:, 1])
        # For round parts open along the tray's long axis. A side-held
        # bolt's long axis instead follows that axis to clear the walls.
        base_heading = _angle(rotation[:, 0]) if self.kind != "bolt" else tray_heading
        heading = _equivalent(base_heading, self.heading, math.pi)
        preferred = rz(heading) @ rx(math.pi)
        if self.support in BOLTS and self.seat.startswith("on:"):
            # D specifies the released part centre. Enter above the observed
            # support tip and open after gravity can finish the last few mm.
            thickness = FLAT_PARTS[self.name][0]
            entry = target + UP * max(0.004, thickness / 3)
            return target, entry, preferred
        if self.kind == "bolt":
            length, head_height, _shank_radius, head_radius = BOLTS[self.name]
            standing = self.assignment.target_pose == "standing_on_head"
            if self.seat.startswith("bore_"):
                support = (
                    FLAT_PARTS[self.support][0] if self.support in FLAT_PARTS else 0.0
                )
                settled = target + UP * (head_height - length / 2 + support)
                release = settled + UP * max(0.0, length - head_height - 0.017)
                place_rotation = _axis_rotation(self.held_axis, UP, preferred)
                return settled, release, place_rotation
            elif standing:
                settled = target + UP * (length / 2)
                release = settled + UP * 0.007
                return settled, release, _axis_rotation(self.held_axis, -UP, preferred)
            bolt_axis = np.r_[np.cos(heading), np.sin(heading), 0.0]
            if (preferred @ self.held_axis) @ bolt_axis < 0:
                bolt_axis *= -1
            settled = target + UP * head_radius
            # Clear both the tray lip and the fingertip envelope before opening.
            release = settled + UP * max(0.023, TRAY_WALL_HEIGHT + PAD_TIP - PAD_CENTER)
            return (
                settled,
                release,
                _axis_rotation(self.held_axis, bolt_axis, preferred),
            )
        thickness, _, _ = FLAT_PARTS[self.name]
        if self.seat.startswith("hex_") and self.pose.yaw is not None:
            expected_flat = _angle(rotation[:, 1])
            heading = _equivalent(
                _angle(self.grasp_rotation[:, 0]) + expected_flat - self.pose.yaw,
                heading,
                math.pi / 3,
            )
            preferred = rz(heading) @ rx(math.pi)
        if self.seat.startswith("hex_") and abs((preferred @ self.held_axis)[2]) < 0.90:
            normal = preferred @ self.held_axis
            preferred = _axis_rotation(
                self.held_axis, UP if normal[2] >= 0 else -UP, preferred
            )
            if self.held_flat_direction is not None:
                predicted_yaw = _angle(preferred @ self.held_flat_direction)
                face_yaw = _equivalent(
                    _angle(rotation[:, 1]), predicted_yaw, math.pi / 3
                )
                preferred = rz(face_yaw - predicted_yaw) @ preferred
        depth = POCKET_DEPTH.get(self.seat, 0.0)
        settled = target + UP * (thickness / 2 - depth)
        clearance = 0.007 + depth if depth else 0.005
        if self.seat == "tray":
            clearance = TRAY_WALL_HEIGHT + PAD_TIP - PAD_CENTER
        return settled, settled + clearance * UP, preferred

    def _side_destination_bias(self, views, proprio):
        """Two independently registered current seat estimates, in robot base."""
        if not self._side_fallback_enabled() or self.seat not in SEAT_KPT:
            return None
        rotation, translation = self.registration
        mouth = rotation @ np.asarray(self.assignment.target_xyz) + translation
        estimates = []
        for role in ("left", "right"):
            view = views.get(role, {})
            points = view.get("fixture_keypoints")
            camera = _camera(role, view, self.registration, proprio)
            if not self._side_view_current(view) or camera is None or points is None:
                return None
            points = np.asarray(points)
            if (
                points.shape != (14, 3)
                or not np.isfinite(points).all()
                or points[SEAT_KPT[self.seat], 2] < 0.4
            ):
                return None
            observed = camera.unproject(points[SEAT_KPT[self.seat], :2], mouth[2])
            if observed is None or not np.isfinite(observed).all():
                return None
            offset = (observed - mouth)[:2]
            if np.linalg.norm(offset) > 0.027:
                return None
            estimates.append((offset, camera.eye))
        if (
            np.linalg.norm(estimates[0][1] - estimates[1][1]) < 0.05
            or np.linalg.norm(estimates[0][0] - estimates[1][0]) > 0.004
        ):
            return None
        return (estimates[0][0] + estimates[1][0]) / 2

    def _destination_bias(self, views, proprio, target):
        """Measure the actual seat/peg in the same wrist image as the hand."""
        wrist = views.get("wrist", {})
        if not self._wrist_view_usable(wrist, proprio):
            return self._side_destination_bias(views, proprio)
        camera = _camera("wrist", wrist, self.registration, proprio)
        if self.seat.startswith("on:") and self.support in BOLTS:
            length, _, _, _ = BOLTS[self.support]
            candidates = []
            for support_z in (0.0, 0.004, BLOCK_HEIGHT):
                center = target.copy()
                center[2] = self.registration[1][2] + support_z + length / 2
                if (
                    not center[2] - length / 2 - 0.010
                    < target[2]
                    < center[2] + length / 2
                ):
                    continue
                match = _find(wrist, camera, self.support, center, 0.037)
                if match is None:
                    continue
                observed = camera.unproject(match[0], center[2])
                if observed is not None:
                    # An upright post can be viewed lower or higher depending
                    # on occlusion. Pick the height with best live reprojection.
                    candidates.append(
                        (
                            np.linalg.norm(observed[:2] - target[:2]),
                            observed[:2] - target[:2],
                        )
                    )
            return min(candidates, key=lambda row: row[0])[1] if candidates else None
        keypoints = wrist.get("fixture_keypoints")
        if keypoints is None:
            return self._side_destination_bias(views, proprio)
        keypoints = np.asarray(keypoints)
        rotation, translation = self.registration
        if self.seat == "tray":
            offsets = []
            for index, corner in enumerate(TRAY_CORNERS, 10):
                if keypoints[index, 2] < 0.40:
                    continue
                physical = rotation @ np.r_[corner, TRAY_WALL_HEIGHT] + translation
                observed = camera.unproject(keypoints[index, :2], physical[2])
                if observed is not None and np.linalg.norm(observed - physical) < 0.030:
                    offsets.append(observed[:2] - physical[:2])
            if len(offsets) >= 2:
                return np.median(offsets, axis=0)
        elif self.seat in SEAT_KPT:
            index = SEAT_KPT[self.seat]
            if keypoints[index, 2] >= 0.40:
                mouth = rotation @ np.asarray(self.assignment.target_xyz) + translation
                seat = camera.unproject(keypoints[index, :2], mouth[2])
                if seat is not None:
                    return (seat - mouth)[:2]
        # A registered wrist can still locate an occluded keypoint from the
        # visible constellation of other fixture landmarks.
        observed_transform = fixture_to_base(wrist, proprio)
        if observed_transform is None:
            return self._side_destination_bias(views, proprio)
        observed_r, observed_t = observed_transform
        target_local = rotation.T @ (target - translation)
        return (observed_r @ target_local + observed_t - target)[:2]

    def _visual_align(self, views, proprio, geometric):
        bias = self._destination_bias(views, proprio, geometric)
        held_seen = self._learn_held(views, proprio)
        if bias is None or not held_seen or np.linalg.norm(bias) > 0.027:
            self.missing += 1
            return False
        if self.seat_bias is None:
            self.seat_bias = np.zeros(2)
        change = bias - self.seat_bias
        self.seat_bias += change * min(0.65, 0.002 / max(1e-7, np.linalg.norm(change)))
        self.last_error_m = float(np.linalg.norm(bias - self.seat_bias))
        self.missing = 0
        return self.last_error_m < 0.004 and self.last_held_error_m < 0.006

    def _safe_laydown(self, views, proprio):
        """Find nearby free tabletop using the registered footprint and part masks."""
        rot, translation = self.registration
        local = rot.T @ (self.pose.center - translation)
        normal = np.eye(2)[np.argmax(abs(local[:2]) / [0.125, 0.115])]
        normal *= np.sign(normal @ local[:2]) or 1.0
        length, _, _, radius = BOLTS[self.name]
        obstacles = []
        for role, view in views.items():
            camera = _camera(role, view, self.registration, proprio)
            if camera is None:
                continue
            for detection in view.get("detections", ()):
                if (
                    detection["class_name"] == self.name
                    or detection["class_name"] == "fixture"
                ):
                    continue
                uv = mask_center(detection)
                point = None if uv is None else camera.unproject(uv, TABLE_Z + 0.025)
                if point is not None:
                    obstacles.append(point[:2])
        tangent = np.array([-normal[1], normal[0]])
        for lateral in (0.0, -0.075, 0.075, -0.130, 0.130):
            candidate = local.copy()
            candidate[:2] += tangent * lateral
            clearance = np.dot(candidate[:2], normal)
            fixture_radius = np.dot(np.abs(normal), [0.125, 0.115])
            required = fixture_radius + length / 2 + 0.030
            candidate[:2] += normal * (
                max(required, clearance + length / 2) - clearance
            )
            candidate[2] = radius + 0.010
            world = rot @ candidate + translation
            world[2] = TABLE_Z + candidate[2]
            # Keep the release away from the documented robot safety box.
            if not (-0.43 < world[0] < 0.88 and -0.53 < world[1] < 0.38):
                continue
            if all(
                np.linalg.norm(world[:2] - point) > length / 2 + 0.035
                for point in obstacles
            ):
                direction = rot @ np.r_[tangent, 0.0]
                direction[2] = 0.0
                return world, _unit(direction)
        return None

    def _verify(self, obs, views):
        proprio = obs["proprio"]
        if proprio["gripper"] < 0.80:
            return False
        center = self.place_center.copy()
        if self.seat_bias is not None:
            center[:2] += self.seat_bias
        # A fully inserted shank is occluded. Verify the visible head at the
        # mouth instead of comparing a raw segmentation centroid to the body.
        if self.kind == "bolt" and self.seat.startswith("bore_"):
            length, head, _, _ = BOLTS[self.name]
            center[2] += (length - head) / 2
        matches = _matches(views, self.registration, proprio, self.name, center, 0.055)
        if len(matches) < 2:
            self.confirmations = 0
            return False
        origins, normals = [], []
        for camera, uv, _ in matches:
            ray = _unit(np.r_[(uv - CENTER_PIXEL) / camera.focal, 1.0] @ camera.axes.T)
            origins.append(camera.eye)
            normals.append(np.eye(3) - np.outer(ray, ray))
        normals = np.asarray(normals)
        normal = normals.sum(0)
        if np.linalg.eigvalsh(normal)[0] < 0.065:
            self.confirmations = 0
            return False
        estimate = np.linalg.solve(
            normal, (normals @ np.asarray(origins)[..., None]).sum(0).ravel()
        )
        residual = np.linalg.norm(
            (normals @ (estimate - origins)[..., None]).squeeze(-1), axis=1
        )
        if residual.max() > 0.013 or abs(estimate[2] - center[2]) > 0.013:
            self.confirmations = 0
            return False
        self.placement_error_m = float(np.linalg.norm(estimate - center))
        self.placement_observed = estimate - (center - self.place_center)
        self.placement_tilt_rad = None
        expected_axis = self.release_expected_axis
        if expected_axis is None and self.held_axis is not None:
            expected_axis = self.place_rotation @ self.held_axis
        if self.kind == "bolt" and expected_axis is not None:
            pose = _bolt_pose(self.name, self.placement_observed, matches)
            if pose is not None:
                cosine = np.clip(np.dot(_unit(pose.axis), _unit(expected_axis)), -1.0, 1.0)
                self.placement_tilt_rad = float(math.acos(cosine))
        elif self.name in FLAT_PARTS:
            fresh_views = {
                role: view for role, view in views.items()
                if view.get("observation_step") == int(obs["step"])
                and view.get("camera_from_fixture") is not None
            }
            fresh_matches = _matches(fresh_views, self.registration, proprio,
                                     self.name, center, 0.055)
            measured_normal = fit_flat_tilt(self.name, FLAT_PARTS[self.name],
                                            self.placement_observed, fresh_matches)
            if measured_normal is not None:
                self.placement_tilt_rad = float(math.acos(np.clip(abs(measured_normal[2]), 0., 1.)))
        if self._placement_needs_redo():
            self.confirmations = 0
            return False
        if self.seat == "tray":
            rotation, translation = self.registration
            local = rotation.T @ (estimate - translation)
            in_seat = np.all(local[:2] > TRAY_INNER[0]) and np.all(
                local[:2] < TRAY_INNER[1]
            )
            if (
                self.kind == "bolt"
                and self.assignment.target_pose == "standing_on_head"
            ):
                pose = _bolt_pose(self.name, estimate, matches)
                in_seat = in_seat and pose is not None and pose.axis[2] < -0.90
        else:
            in_seat = np.linalg.norm(estimate[:2] - center[:2]) < 0.010
        # A 1 mm change is below the uncalibrated mask/registration noise.
        # Require a larger measured stability band before certifying release.
        still = (
            self.last_evidence is None
            or np.linalg.norm(estimate - self.last_evidence) < 0.006
        )
        self.last_evidence = estimate
        self.confirmations = self.confirmations + 1 if in_seat and still else 0
        return self.confirmations >= 3

    def _placement_needs_redo(self):
        return (
            self.placement_error_m is not None and self.placement_error_m > 0.004
        ) or (
            self.placement_tilt_rad is not None
            and self.placement_tilt_rad > math.radians(25)
        )

    def _redo_observed_placement(self, step, act_seconds):
        if step >= 1000 or self.placement_redos >= 2 or self.placement_observed is None:
            return None
        if not self._placement_needs_redo():
            return None
        self.placement_redos += 1
        prior = self.placement_observed.copy()
        self.final_state = None
        self.final_progress = None
        self.final_pending = False
        self.held = self.held_axis = self.held_flat_direction = None
        return self._retry_at(step, act_seconds, "observed_placement_deviation", prior,
                              placement_redo=True)

    @property
    def final_placement_active(self):
        return (
            self.final_pending or self.final_state is not None
        ) and self.stage not in {"done", "failed"}

    def placement_telemetry(self):
        state = self.final_state or {}
        return {
            **self.final_counts,
            "active": self.final_placement_active,
            "phase": self.stage,
            "reason": state.get("event", self.reason),
            "search_index": state.get("index", 0),
            "max_command_joint_lag_rad": state.get("max_joint_lag_rad"),
            "joint_contact_seen": state.get("joint_contact_seen", False),
            "holding_basis": "nominal_held_geometry_and_measured_aperture",
            "contact_basis": "small_command_lead_and_low_motion_not_force",
            "opening_center_z": None if not state else float(state["release"][2]),
            "seated_center_z": None if not state else float(state["geometric"][2]),
            "bore_standoff": state.get("bore_standoff"),
            "part_release_requested_step": None
            if self.part_release_budget is None
            else self.part_release_budget["requested"],
            "part_release_effective_step": None
            if self.part_release_budget is None
            else self.part_release_budget["effective"],
            "part_release_overrun_steps": 0
            if self.part_release_budget is None
            else self.part_release_budget.get("overrun", 0),
            "part_local_budget_exhausted": False
            if self.part_release_budget is None
            else self.part_release_budget.get("exhausted", False),
        }

    def _final_holding(self, proprio):
        return (
            self.held is not None
            and self.held_axis is not None
            and self.pose is not None
            and np.isfinite(self.held).all()
            and self.grip < 0.5
            and 0.036 < float(proprio["gripper"]) < 0.8
        )

    def _final_geometry(self):
        geometric, release, rotation = self._place_geometry()
        if self.kind == "bolt" and self.insertion_yaw is not None:
            rotation = rz(self.insertion_yaw) @ rotation
        if self.seat_bias is not None:
            geometric = geometric.copy()
            release = release.copy()
            geometric[:2] += self.seat_bias
            release[:2] += self.seat_bias
        return geometric, release, rotation

    def _monitor_final_progress(self, obs):
        if (
            self.stage not in {"align", "insert"}
            or self.regrasp_target is not None
            or not self._final_holding(obs["proprio"])
        ):
            return False
        geometric, release, rotation = self._final_geometry()
        ee = np.asarray(obs["proprio"]["ee_pos"], dtype=float)
        part = ee + _rotation(obs["proprio"]) @ self.held
        lateral = float(np.linalg.norm(part[:2] - geometric[:2]))
        palm = release - rotation @ self.held
        # Original align can be ~46 mm above the seated centre. Trigger on XY,
        # with a separate measured vertical window around the opening trajectory.
        if lateral > 0.010 or not -0.008 <= ee[2] - palm[2] <= 0.075:
            return False
        step = int(obs["step"])
        error = lateral + max(0.0, ee[2] - palm[2])
        if self.final_progress is None:
            self.final_progress = {"best": error, "step": step}
        elif error <= self.final_progress["best"] - 0.001:
            self.final_progress.update(best=error, step=step)
        if self._admit_part_release_budget(obs, palm, rotation):
            self._start_final_placement(obs, geometric, release, rotation)
            return True
        if step - self.final_progress["step"] < 40:
            return False
        self._start_final_placement(obs, geometric, release, rotation)
        return True

    def _final_enter(self, phase, step):
        self.final_state["phase"] = phase
        self._enter(phase, int(step))

    def _start_final_placement(self, obs, geometric=None, release=None, rotation=None):
        if self.final_state is None:
            if geometric is None:
                geometric, release, rotation = self._final_geometry()
            self.final_state = {
                "geometric": geometric.copy(),
                "release": release.copy(),
                "rotation": rotation.copy(),
                "grip": self.grip,
                "released": False,
                "event": "near_seat_stall",
                "index": 0,
                "point_step": int(obs["step"]),
                "best_score": float("inf"),
                "best_palm": np.asarray(obs["proprio"]["ee_pos"]).copy(),
                "best_rotation": _rotation(obs["proprio"]),
                "last_palm": None,
                "stall_step": int(obs["step"]),
            }
            self.final_counts["starts"] += 1
        self.final_counts["cycles"] += 1
        self.final_pending = False
        self.resumed_alignment = True
        self.force_fresh_views = False
        self.final_state.update(
            index=0,
            palm_contact_seen=False,
            lift=np.asarray(obs["proprio"]["ee_pos"]) + UP * 0.015,
            lift_rotation=_rotation(obs["proprio"]),
            event="lift_and_refresh",
        )
        palm = self.final_state["release"] - self.final_state["rotation"] @ self.held
        self._admit_part_release_budget(obs, palm, self.final_state["rotation"])
        if self.part_release_budget is not None and type(self.part_release_step) is int:
            self.force_fresh_views = True
            self.final_state["event"] = "part_horizon_reestimate_without_extra_lift"
            self._final_enter("final_observe", obs["step"])
        else:
            self._final_enter("final_lift", obs["step"])

    def _final_motion(self, proprio, goal, rotation, grip):
        # Compatible with c334a35's measured-lead limit, restricted to these
        # final-placement phases; existing grasp descent is unchanged.
        ee = np.asarray(proprio["ee_pos"], dtype=float)
        count = 4
        if (
            self.part_release_budget is not None
            and type(self.part_release_step) is int
            and self.final_state is not None
            and self.stage == "final_align"
            and self.held is not None
        ):
            opening = (
                self.final_state["release"] - self.final_state["rotation"] @ self.held
            )
            if (
                ee[2] - opening[2] > 0.020 + 1e-9
                and np.asarray(goal)[2] < ee[2] - 0.0001
            ):
                count = 2
        shift = np.clip(np.asarray(goal) - ee, -0.004, 0.004)
        if count == 2:
            shift *= min(1.0, 0.001 / max(1e-12, np.linalg.norm(shift)))
        waypoint = ee + shift
        waypoint[2] = max(waypoint[2], ee[2] - 0.001)
        if self.stage in ("final_align", "final_search") and self.contact_insertion:
            target = _insertion_command(self.command, ee[2], waypoint, rotation, count, 0.006, proprio.get("joint_pos"))
        else:
            target = _pose_command(self.command, waypoint, rotation, count, 0.006)
        planned = arm(self.command)[0]
        down = planned[2] - arm(target)[0][2]
        if down > 0:
            allowance = min(
                0.001 if count == 2 else 0.004, max(0.0, planned[2] - ee[2] + 0.001)
            )
            target = self.command + (target - self.command) * min(1.0, allowance / down)
        delta = (target - self.command) / count
        self.command = target
        self.grip = float(grip)
        return _chunk(delta, self.grip, count)

    def _record_final_sample(self, proprio):
        state = self.final_state
        ee, actual = np.asarray(proprio["ee_pos"]), _rotation(proprio)
        part = ee + actual @ self.held
        score = np.linalg.norm(part[:2] - state["release"][:2]) + 0.3 * abs(
            part[2] - state["release"][2]
        )
        score += 0.001 * np.linalg.norm(cv2.Rodrigues(state["rotation"] @ actual.T)[0])
        if (
            np.isfinite(score)
            and score < state["best_score"]
            and -0.49 <= ee[0] <= 0.94
            and -0.59 <= ee[1] <= 0.44
        ):
            state.update(
                best_score=float(score),
                best_palm=ee.copy(),
                best_rotation=actual.copy(),
            )

    def _observed_at_final_seat(self, obs, views):
        state = self.final_state
        current = {
            role: view
            for role, view in views.items()
            if view.get("observation_step") == int(obs["step"])
        }
        center = state["geometric"].copy()
        if self.kind == "bolt" and self.seat.startswith("bore_"):
            length, head, _, _ = BOLTS[self.name]
            center[2] += (length - head) / 2
        matches = _matches(
            current, self.registration, obs["proprio"], self.name, center, 0.055
        )
        if len(matches) < 2:
            return False
        normals = []
        eyes = []
        for camera, uv, _ in matches:
            ray = _unit(np.r_[(uv - CENTER_PIXEL) / camera.focal, 1.0] @ camera.axes.T)
            normals.append(np.eye(3) - np.outer(ray, ray))
            eyes.append(camera.eye)
        normals = np.asarray(normals)
        matrix = normals.sum(0)
        if np.linalg.eigvalsh(matrix)[0] < 0.065:
            return False
        estimate = np.linalg.solve(
            matrix, (normals @ np.asarray(eyes)[..., None]).sum(0).ravel()
        )
        residual = np.linalg.norm(
            (normals @ (estimate - eyes)[..., None]).squeeze(-1), axis=1
        )
        return bool(
            np.isfinite(estimate).all()
            and residual.max() < 0.006
            and np.linalg.norm(estimate[:2] - center[:2]) < 0.004
            and abs(estimate[2] - center[2]) < 0.004
        )

    def _final_release(self, obs, reason):
        state = self.final_state
        if not state["released"]:
            self.final_counts["releases"] += 1
            state.update(released=True, event=reason)
        self.release_palm = np.asarray(obs["proprio"]["ee_pos"]).copy()
        self.place_center = state["geometric"].copy()
        if self.held_axis is not None:
            self.release_expected_axis = state["rotation"] @ self.held_axis
        self.place_rotation = _rotation(obs["proprio"])
        self.force_fresh_views = False
        self.final_pending = False
        # A commanded open is no longer a carried-offset assertion. Verification
        # remains ordinary visual feedback, never a kinematic success signal.
        self.held = self.held_axis = None
        self.reason = reason
        self._enter("release", int(obs["step"]))
        return self._release_open()

    def _admit_part_release_budget(self, obs, palm, rotation):
        requested = self.part_release_step
        if type(requested) is not int or requested < 0:
            return False
        if self.part_release_budget is None:
            ee = np.asarray(obs["proprio"]["ee_pos"], dtype=float)
            # Far multipart travel observes again after two rows, retaining
            # the same 1mm measured lead. Last20mm keeps four physical rows.
            # These scheduling estimates never authorize a release.
            distance = max(0.0, float(ee[2] - palm[2]) - 0.003)
            lateral = float(np.linalg.norm(ee[:2] - palm[:2]))
            angle = float(
                np.linalg.norm(cv2.Rodrigues(rotation @ _rotation(obs["proprio"]).T)[0])
            )
            far_distance = max(0.0, distance - 0.020)
            near_distance = min(distance, 0.020)
            descent_steps = math.ceil(far_distance / 0.0005) + math.ceil(
                near_distance / 0.00025
            )
            approach_steps = max(
                descent_steps,
                math.ceil(lateral / 0.001) * 4,
                math.ceil(angle / 0.02),
            )
            self.part_release_budget = {
                "requested": requested,
                "effective": max(requested, int(obs["step"]) + approach_steps + 12),
                "prepare_steps": approach_steps + 12,
                "overrun": 0,
            }
        return (
            int(obs["step"])
            >= self.part_release_budget["requested"]
            - self.part_release_budget["prepare_steps"]
        )

    def _part_safe_open(self, obs, *, best_effort=False):
        state = self.final_state
        ee = np.asarray(obs["proprio"]["ee_pos"], dtype=float)
        actual = _rotation(obs["proprio"])
        part = ee + actual @ self.held
        angle = float(np.linalg.norm(cv2.Rodrigues(state["rotation"] @ actual.T)[0]))
        velocity = np.asarray(obs["proprio"].get("joint_vel", ()), dtype=float)
        lateral_tolerance = 0.009 if best_effort else 0.004
        height_error = part[2] - state["release"][2]
        height_ok = (
            -0.002 <= height_error <= 0.008
            if best_effort
            else abs(height_error) <= 0.004
        )
        measured_q = np.asarray(obs["proprio"].get("joint_pos", ()), dtype=float)
        small_lead = not best_effort or (
            measured_q.shape == (6,)
            and np.isfinite(measured_q).all()
            and np.max(abs(self.command - measured_q)) <= 0.03
            and np.linalg.norm(arm(self.command)[0] - ee) <= 0.006
        )
        return bool(
            np.isfinite(part).all()
            and np.linalg.norm(part[:2] - state["release"][:2]) <= lateral_tolerance
            and height_ok
            and small_lead
            and angle <= (0.15 if best_effort else 0.12)
            and velocity.shape == (6,)
            and np.isfinite(velocity).all()
            and np.max(abs(velocity)) <= (0.15 if best_effort else 0.25)
        )

    def _part_bore_standoff_open(self, obs):
        """Release a stationary upright shaft over its own observed bore mouth.

        Radii are from published fixture_v3.json. This is restricted to the
        spent multipart budget; normal insertion/release height is unchanged.
        """
        budget = self.part_release_budget
        state = self.final_state
        step = int(obs["step"])
        matches = {
            "bolt_m16x50": ("bore_m16", 0.010),
            "bolt_m24x70": ("bore_m24", 0.014),
            "bolt_m30x100": ("bore_m30", 0.0175),
        }
        match = matches.get(self.name)
        if (
            type(self.part_release_step) is not int
            or budget is None
            or state is None
            or match is None
            or self.seat != match[0]
            or self.support is not None
            or self.assignment.target_pose != "inserted"
            or not self._final_holding(obs["proprio"])
            or step < budget["requested"]
            or (not budget.get("exhausted", False) and step < budget["effective"])
        ):
            return False
        proprio = obs["proprio"]
        ee = np.asarray(proprio["ee_pos"], dtype=float)
        actual = _rotation(proprio)
        axis = _unit(actual @ self.held_axis)  # directed shank-tip toward head
        length, head, radius, _ = BOLTS[self.name]
        center = ee + actual @ self.held
        tip = center - axis * (length / 2)
        # Generic settled centre = mouth + head - length/2. The observed bias
        # already lives in state.geometric, so it is applied exactly once.
        mouth = state["geometric"] + UP * (length / 2 - head)
        radial = float(np.linalg.norm(tip[:2] - mouth[:2]))
        height = float(tip[2] - mouth[2])
        clearance = match[1] - radius - 0.0005
        measured = np.asarray(proprio.get("joint_pos", ()), dtype=float)
        velocity = np.asarray(proprio.get("joint_vel", ()), dtype=float)
        valid = (
            np.isfinite(tip).all()
            and np.isfinite(mouth).all()
            and axis[2] >= math.cos(math.radians(3))
            and radial <= clearance
            and -0.020 <= height <= 0.012
            and measured.shape == velocity.shape == (6,)
            and np.isfinite(measured).all()
            and np.isfinite(velocity).all()
            and np.max(abs(velocity)) <= 0.15
            and np.max(abs(self.command - measured)) <= 0.03
            and np.linalg.norm(arm(self.command)[0] - ee) <= 0.006
        )
        if not valid:
            budget.pop("bore_standoff_window", None)
            return False
        previous = budget.get("bore_standoff_window")
        if (
            previous is None
            or np.linalg.norm(ee - previous["palm"]) > 0.001
            or np.linalg.norm(cv2.Rodrigues(actual @ previous["rotation"].T)[0]) > 0.02
        ):
            budget["bore_standoff_window"] = {
                "step": step,
                "palm": ee.copy(),
                "rotation": actual.copy(),
            }
            return False
        if step - previous["step"] < 12:
            return False
        state["bore_standoff"] = {
            "tip_radial_error_m": radial,
            "tip_above_mouth_m": height,
            "radial_clearance_m": clearance,
            "stable_steps": step - previous["step"],
            "basis": "observed_pose_and_published_shaft_bore_geometry",
        }
        return True

    def _advance_part_placement(self, obs, views):
        state = self.final_state
        budget = self.part_release_budget
        step = int(obs["step"])
        proprio = obs["proprio"]
        ee = np.asarray(proprio["ee_pos"], dtype=float)
        budget["overrun"] = max(0, step - budget["requested"])
        self._record_final_sample(proprio)
        if self.stage == "final_observe":
            fresh = all(
                views.get(role, {}).get("observation_step") == step
                for role in ("wrist", "left", "right")
            )
            if not fresh and step - self.stage_step < 8:
                self.force_fresh_views = True
                return self._hold(state["grip"], 4)
            self.force_fresh_views = False
            if fresh:
                self._learn_held(views, proprio)
                geometric, release, rotation = self._final_geometry()
                bias = self._destination_bias(views, proprio, geometric)
                if (
                    bias is not None
                    and np.isfinite(bias).all()
                    and np.linalg.norm(bias) < 0.027
                ):
                    self.seat_bias = np.asarray(bias).copy()
                    geometric, release, rotation = self._final_geometry()
                if all(
                    np.isfinite(row).all() for row in (geometric, release, rotation)
                ):
                    state.update(
                        geometric=geometric.copy(),
                        release=release.copy(),
                        rotation=rotation.copy(),
                    )
            state["event"] = (
                "part_budget_fresh_reestimate"
                if fresh
                else "part_budget_previous_estimate"
            )
            budget.update(last_progress_step=step, best_error=float("inf"))
            self._final_enter("final_align", step)
            return None
        if self._part_safe_open(obs):
            reason = (
                "part_release_safe_open"
                if step <= budget["requested"]
                else "part_release_horizon_overrun_safe_open"
            )
            return self._final_release(obs, reason)
        if (
            step >= budget["requested"] or budget.get("exhausted", False)
        ) and self._part_safe_open(obs, best_effort=True):
            # Once the requested horizon arrives, an already safe practical
            # opening must not wait for the 64-step search budget to expire.
            reason = (
                "part_budget_best_effort_near_seat_open"
                if budget.get("exhausted", False)
                else "part_release_horizon_practical_open"
            )
            return self._final_release(obs, reason)
        if self._part_bore_standoff_open(obs):
            return self._final_release(obs, "part_budget_aligned_bore_standoff_open")
        # Preserve 48 steps for opening, retracting and the next assignment.
        # A spent local search returns to a measured reachable pose and opens,
        # rather than continuing a blocked descent through the episode cap.
        finish_step = min(budget["requested"], getattr(self, "step_limit", STOP_STEP)) - 64
        if step >= finish_step:
            if "finish_start" not in budget:
                budget.update(
                    finish_start=step,
                    finish_palm=state["best_palm"].copy(),
                    finish_rotation=state["best_rotation"].copy(),
                )
            age = step - budget["finish_start"]
            if age >= 16 or (
                age >= 4
                and self._near(
                    proprio, budget["finish_palm"], budget["finish_rotation"], 0.005
                )
            ):
                return self._final_release(obs, "part_deadline_measured_best_estimate_open")
            state["event"] = "part_deadline_return_to_measured_best_pose"
            return self._final_motion(
                proprio, budget["finish_palm"], budget["finish_rotation"], state["grip"]
            )
        # The deadline cannot license opening at the lifted align pose or at an
        # unsafe lateral offset. Continue the existing guarded local descent.
        palm = state["release"] - state["rotation"] @ self.held
        goal = palm.copy()
        lateral = np.linalg.norm(ee[:2] - palm[:2])
        angle = np.linalg.norm(
            cv2.Rodrigues(state["rotation"] @ _rotation(proprio).T)[0]
        )
        if lateral > 0.006 or angle > 0.15:
            goal[2] = max(ee[2], palm[2] + 0.010)
        if budget.get("exhausted", False):
            state["event"] = "part_budget_spent_guarded_descent_only"
            return self._final_motion(proprio, goal, state["rotation"], state["grip"])
        error = lateral + max(0.0, float(ee[2] - palm[2]))
        if error < budget.get("best_error", float("inf")) - 0.0005:
            budget.update(best_error=error, last_progress_step=step)
        if "search_start" not in budget and (
            step - budget.get("last_progress_step", step) >= 12
            or step >= budget["effective"]
        ):
            budget["search_start"] = step
        if "search_start" in budget:
            elapsed = step - budget["search_start"]
            if elapsed < 48:
                index = min(11, elapsed // 4)
                offset = _placement_spiral(2)[index]
                yaw = (
                    math.radians((0, 1, 2, 3, 4, 5, 4, 3, 2, 1, 0, -1)[index])
                    if abs((state["rotation"] @ self.held_axis)[2]) >= 0.95
                    else 0.0
                )
                rotation = rz(yaw) @ state["rotation"]
                goal = state["release"] + np.r_[offset, 0.0] - rotation @ self.held
                # Never search laterally across the lip while too low.
                if lateral > 0.006:
                    goal[2] = max(ee[2], palm[2] + 0.010)
                state["event"] = "part_budget_bounded_local_search"
                return self._final_motion(proprio, goal, rotation, state["grip"])
            if elapsed < 64:
                # Revisit the closest measured XY, at the actual practical
                # opening height; the measured safe-open test still decides.
                best = state["best_palm"]
                if np.linalg.norm(best[:2] - palm[:2]) <= 0.004:
                    goal[:2] = best[:2]
                state["event"] = "part_budget_best_reachable_opening"
            else:
                budget["exhausted"] = True
                if self._part_safe_open(obs, best_effort=True):
                    return self._final_release(
                        obs, "part_budget_best_effort_near_seat_open"
                    )
                state["event"] = "part_budget_spent_guarded_descent_only"
                return self._final_motion(
                    proprio, goal, state["rotation"], state["grip"]
                )
        else:
            state["event"] = "part_budget_guarded_descent"
        return self._final_motion(proprio, goal, state["rotation"], state["grip"])

    def _advance_final_placement(self, obs, views, act_seconds):
        state = self.final_state
        proprio = obs["proprio"]
        step = int(obs["step"])
        ee = np.asarray(proprio["ee_pos"])
        age = step - self.stage_step
        if self.part_release_budget is not None and type(self.part_release_step) is int:
            return self._advance_part_placement(obs, views)
        if (
            step >= getattr(self, "step_limit", STOP_STEP) - 96
            or act_seconds >= getattr(self, "act_limit_s", 55.0) - 8
        ):
            return self._final_release(obs, "placement_deadline_best_estimate")
        self._record_final_sample(proprio)
        if self.stage == "final_lift":
            if np.linalg.norm(ee - state["lift"]) < 0.005 or age >= 24:
                self.force_fresh_views = True
                self._final_enter("final_observe", step)
                return self._hold(state["grip"], 4)
            return self._final_motion(
                proprio, state["lift"], state["lift_rotation"], state["grip"]
            )
        if self.stage == "final_observe":
            fresh = all(
                views.get(role, {}).get("observation_step") == step
                for role in ("wrist", "left", "right")
            )
            if not fresh and age < 16:
                self.force_fresh_views = True
                return self._hold(state["grip"], 4)
            self.force_fresh_views = False
            if fresh:
                self._learn_held(views, proprio)
                geometric, release, rotation = self._final_geometry()
                bias = self._destination_bias(views, proprio, geometric)
                if (
                    bias is not None
                    and np.isfinite(bias).all()
                    and np.linalg.norm(bias) < 0.027
                ):
                    # Bias is measured against the nominal assignment, rather
                    # than compounded from a previous search cycle.
                    self.seat_bias = np.asarray(bias).copy()
                    geometric, release, rotation = self._final_geometry()
                state.update(
                    geometric=geometric.copy(),
                    release=release.copy(),
                    rotation=rotation.copy(),
                )
            state["event"] = (
                "fresh_views_reestimated" if fresh else "bounded_refresh_best_estimate"
            )
            self._final_enter("final_align", step)
            return None
        palm = state["release"] - state["rotation"] @ self.held
        if self.stage == "final_align":
            goal = palm + UP * 0.006
            if (
                np.linalg.norm(ee[:2] - goal[:2]) < 0.004
                and abs(ee[2] - goal[2]) < 0.006
            ) or age >= 40:
                state.update(
                    index=0, point_step=step, last_palm=ee.copy(), stall_step=step
                )
                self._final_enter("final_search", step)
                return None
            return self._final_motion(proprio, goal, state["rotation"], state["grip"])
        if self.stage == "final_best":
            if (
                self._near(proprio, state["best_palm"], state["best_rotation"], 0.005)
                or age >= 16
            ):
                return self._final_release(obs, "bounded_two_cycle_best_estimate")
            return self._final_motion(
                proprio, state["best_palm"], state["best_rotation"], state["grip"]
            )
        # Both observations at the seat and a tightly limited kinematic settle
        # can justify opening. Neither proves low force or organiser success.
        if self._observed_at_final_seat(obs, views):
            return self._final_release(obs, "observed_part_at_seat_then_open")
        previous = state["last_palm"]
        if previous is None or np.linalg.norm(ee - previous) > 0.0005:
            state.update(last_palm=ee.copy(), stall_step=step)
        low_motion = step - state["stall_step"] >= 12
        velocity = np.asarray(proprio.get("joint_vel", [float("inf")] * 6))
        small_lead = abs(arm(self.command)[0][2] - ee[2]) <= 0.003
        measured_q = np.asarray(proprio.get("joint_pos", ()), dtype=float)
        small_joint_lead = (
            measured_q.shape == (6,)
            and np.isfinite(measured_q).all()
            and np.max(abs(self.command - measured_q)) <= 0.02
        )
        near_mouth = True
        if self.seat.startswith("hex_") and self.name in FLAT_PARTS:
            part_center = ee + _rotation(proprio) @ self.held
            mouth = (
                self.registration[0] @ np.asarray(self.assignment.target_xyz)
                + self.registration[1]
            )
            bottom_above_mouth = (
                part_center[2] - FLAT_PARTS[self.name][0] / 2 - mouth[2]
            )
            near_mouth = -0.002 <= bottom_above_mouth <= 0.010
        if (
            low_motion
            and np.max(abs(velocity)) < 0.15
            and small_lead
            and small_joint_lead
            and near_mouth
            and abs(ee[2] - palm[2]) < 0.004
            and np.linalg.norm(ee[:2] - palm[:2]) < 0.0035
        ):
            return self._final_release(obs, "kinematic_settle_proxy_then_open")
        measured_joints = np.asarray(proprio.get("joint_pos", ()), dtype=float)
        if measured_joints.shape == (6,) and np.isfinite(measured_joints).all():
            joint_lag = float(np.max(abs(self.command - measured_joints)))
            state["max_joint_lag_rad"] = joint_lag
            if joint_lag > 0.04 and arm(measured_joints)[0][2] - arm(self.command)[0][2] > 0.001:
                state["joint_contact_seen"] = True
        if ee[2] - arm(self.command)[0][2] > 0.003 or state.get("joint_contact_seen"):
            state["palm_contact_seen"] = True
        pattern = _placement_spiral()
        if step - state["point_step"] >= 4:
            state["index"] += 1
            state["point_step"] = step
        if state["index"] >= len(pattern):
            if self.final_counts["cycles"] < 2:
                self._start_final_placement(obs)
                return self._final_motion(
                    proprio, state["lift"], state["lift_rotation"], state["grip"]
                )
            self._final_enter("final_best", step)
            return None
        index = state["index"]
        offset = _insertion_search(index) if state.get("palm_contact_seen") and self.contact_insertion else pattern[index]
        sweep = (0, 1, 2, 3, 4, 5, 4, 3, 2, 1, 0, -1, -2, -3, -4, -5, -4, -3, -2, -1)
        yaw = (
            math.radians(sweep[state["index"] % len(sweep)])
            if abs((state["rotation"] @ self.held_axis)[2]) >= 0.95
            else 0.0
        )
        if self.kind == "nut" and self.contact_insertion and state.get("palm_contact_seen"):
            yaw = math.radians(10.0) * math.sin(math.tau * index / 12.0)
        rotation = rz(yaw) @ state["rotation"]
        goal = state["release"] + np.r_[offset, 0.0] - rotation @ self.held
        return self._final_motion(proprio, goal, rotation, state["grip"])

    def _retry_at(self, step, act_seconds, reason, prior, placement_redo=False):
        if step >= 1050 or (not placement_redo and not self.retry.request(step, act_seconds)):
            return self._fail(reason, step)
        self.attempt += 1
        self.release_expected_axis = None
        self.pick_verify_step = None
        self.pick_verified = False
        self.insertion_yaw = None
        self.transport_replanned = False
        self.reason = reason
        self.prior = prior.copy()
        self.pose = self.seat_bias = self.last_evidence = None
        self.confirmations = 0
        self._enter("localize", step)
        return self._hold(1.0)

    def _advance(self, obs, views, transform, act_seconds):
        proprio, step = obs["proprio"], int(obs["step"])
        ee = np.asarray(proprio["ee_pos"])
        actual_rotation = _rotation(proprio)
        age = step - self.stage_step
        stage = self.stage
        closed = stage in HOLDING_STAGES and self.grip < 0.5
        if self.done or self.failed:
            return self._hold(self.grip, 16)
        if step >= getattr(self, "step_limit", STOP_STEP) or act_seconds >= getattr(
            self, "act_limit_s", 55.0
        ):
            return self._fail("episode_watchdog", step)
        if self.registration is None:
            self.registration = transform
            if self.registration is None and "wrist" in views:
                self.registration = fixture_to_base(views["wrist"], proprio)
            if self.registration is not None:
                r, t = self.registration
                self.prior = r @ np.asarray(self.assignment.source_xyz) + t
        if stage in FINAL_PLACEMENT_STAGES:
            return self._advance_final_placement(obs, views, act_seconds)
        missed = self._source_still_on_table(obs, views)
        if missed is not None:
            self.grasp_contradictions += 1
            self.table_witness = None
            self.held = self.held_axis = self.held_flat_direction = None
            self.final_progress = None
            return self._retry_at(
                step, act_seconds, "multiview_source_still_on_table", missed
            )
        if self._monitor_final_progress(obs):
            return self._advance_final_placement(obs, views, act_seconds)
        if stage == "localize":
            if self.registration is not None and self._source(views, proprio):
                self._enter("approach", step)
                return None
            elif age >= LIMITS[stage]:
                return self._fail("assigned_part_pose_unobserved", step)
            return self._hold(1.0)
        if (
            stage == "approach"
            and self.kind != "bolt"
            and np.linalg.norm(ee[:2] - self.grasp[:2]) < 0.070
        ):
            self._source(views, proprio)
        if stage == "close":
            aperture = float(proprio["gripper"])
            settled = (
                age >= 12
                and self.last_close_aperture is not None
                and 0.08 < aperture < 0.65
                and abs(aperture - self.last_close_aperture) < 0.004
            )
            self.last_close_aperture = aperture
            if settled or age >= 22:
                self.held = actual_rotation.T @ (self.pose.center - ee)
                self.held_axis = actual_rotation.T @ self.pose.axis
                self._enter("lift", step)
                return self._hold(0.0, 2)
            return self._hold(0.0)
        if stage == "release":
            if age >= 24 or (age >= 12 and proprio["gripper"] >= 0.95):
                self._enter("retreat", step)
                return None
            return self._release_open()
        if stage == "verify":
            if self.regrasp_target is not None:
                self.regrasped = True
                self.prior = self.regrasp_target[0].copy()
                self.prior[2] -= 0.008
                self.regrasp_target = None
                self.pose = None
                self._enter("localize", step)
            elif self._verify(obs, views):
                self.done = True
                self.reason = "released_part_stable_at_seat"
                self._enter("done", step)
            elif age >= LIMITS[stage]:
                redo = self._redo_observed_placement(step, act_seconds)
                if redo is not None:
                    return redo
                if self.final_state is not None and self.final_state["released"]:
                    self.held = self.held_axis = None
                    self.final_pending = False
                    return self._fail("final_released_placement_unverified", step)
                return self._retry_at(
                    step, act_seconds, "placement_unverified", self.place_center
                )
            return self._hold(1.0)
        # Axial reorientation can take more joint travel than flat transfer.
        # The generic carry timeout otherwise interrupts a converging wrist.
        phase_limit = (
            184
            if stage == "carry" and self.insertion_yaw is not None
            else LIMITS[stage]
        )
        if stage == "lift" and self.pick_verify_step is not None:
            phase_limit = max(phase_limit, self.pick_verify_step - self.stage_step + 24)
        if stage == "descend":
            descent = self._record_descent(proprio, step)
            phase_limit = descent["phase_limit_steps"]
            if step - descent["last_progress_step"] > 40:
                return self._retry_at(
                    step, act_seconds, "descent_no_measured_progress", self.prior
                )
        if age >= phase_limit:
            if closed and stage != "recover":
                self.reason = f"waypoint_timeout_{stage}"
                self.recovery_goal = ee + UP * 0.060
                self._enter("recover", step)
                return self._hold(0.0)
            if stage == "recover":
                return self._fail(self.reason, step)
            if stage in ("approach", "descend"):
                return self._retry_at(
                    step, act_seconds, f"waypoint_timeout_{stage}", self.prior
                )
            return self._fail(f"waypoint_timeout_{stage}", step)
        if stage == "recover":
            if self._near(proprio, self.recovery_goal, actual_rotation):
                return self._fail(self.reason, step)
            return self._motion(proprio, self.recovery_goal, actual_rotation, 0.0)
        if stage in ("approach", "descend", "lift"):
            reach = PAD_TIP - 0.002 if self.kind == "washer" else PAD_CENTER
            goal = self.grasp - self.grasp_rotation[:, 2] * reach
            rotation = self.grasp_rotation
            if stage == "approach":
                goal[2] = max(
                    goal[2] + 0.065,
                    self.registration[1][2] + BLOCK_HEIGHT + PAD_TIP + 0.022,
                )
            elif stage == "lift":
                goal[2] = max(
                    goal[2] + 0.110,
                    self.registration[1][2] + BLOCK_HEIGHT + PAD_TIP + 0.045,
                )
                if self.pose.mode == "leaning":
                    outward = self.pose.center - self.registration[1]
                    goal[:2] += 0.045 * _unit(outward[:2])
                self._learn_held(views, proprio)
            grip = float(stage != "lift")
            if self._near(
                proprio, goal, rotation, 0.006 if stage == "descend" else 0.012
            ):
                if stage == "lift":
                    if proprio["gripper"] < 0.036:
                        return self._retry_at(
                            step, act_seconds, "empty_grasp", self.prior
                        )
                    if not self.pick_verified:
                        self.pick_verified = self._carried_pick_visible(obs, views)
                        if not self.pick_verified:
                            if self.pick_verify_step is None:
                                self.pick_verify_step = step
                            if step - self.pick_verify_step < 16:
                                self.force_fresh_views = True
                                return self._hold(self.grip, 4)
                            return self._retry_at(
                                step, act_seconds, "carried_part_not_visibly_verified", self.prior
                            )
                    if (
                        self.kind == "bolt"
                        and self.pose.mode == "upright"
                        and self.pose.axis[2] < 0
                        and self.seat.startswith("bore_")
                        and not self.regrasped
                    ):
                        self.regrasp_target = self._safe_laydown(views, proprio)
                        if self.regrasp_target is None:
                            return self._fail("no_observed_clear_regrasp_site", step)
                    self._enter("carry", step)
                    return None
                elif stage == "descend":
                    self._enter("close", step)
                    return self._hold(0.0)
                else:
                    self._enter("descend", step)
                    return None
            return self._motion(proprio, goal, rotation, grip, stage == "descend")
        if stage == "retreat":
            goal = self.release_palm + UP * 0.112
            if self._near(proprio, goal, self.place_rotation, 0.017):
                self._enter("verify", step)
                return self._hold(1.0, 4)
            return self._motion(proprio, goal, self.place_rotation, 1.0)
        if stage == "carry":
            self._learn_held(views, proprio)
            if (
                self.held_flat_direction is None
                and self.seat.startswith("hex_")
                and abs(self.pose.axis[2]) < 0.90
                and abs((actual_rotation @ self.held_axis)[2]) > 0.96
            ):
                estimate = _observe(
                    views,
                    self.registration,
                    proprio,
                    self.name,
                    ee + actual_rotation @ self.held,
                )
                if estimate is not None and estimate.yaw is not None:
                    self.held_flat_direction = (
                        actual_rotation.T
                        @ np.r_[np.cos(estimate.yaw), np.sin(estimate.yaw), 0.0]
                    )
        geometric, release, rotation = self._place_geometry()
        if self.regrasp_target is not None:
            geometric, axis = self.regrasp_target
            release = geometric.copy()
            rotation = _axis_rotation(self.held_axis, axis, self.grasp_rotation)
        vertical_bolt = (
            self.kind == "bolt"
            and self.regrasp_target is None
            and (
                self.seat.startswith("bore_")
                or self.assignment.target_pose == "standing_on_head"
            )
        )
        nominal = rotation
        if vertical_bolt:
            if self.insertion_yaw is None:
                clearance = self.registration[1][2] + BLOCK_HEIGHT + PAD_TIP + 0.049
                self.insertion_yaw = _insertion_yaw(
                    self.command, release, self.held, rotation, clearance
                )
                if self.insertion_yaw is None:
                    return self._fail("no_reachable_vertical_transport_pose", step)
            rotation = rz(self.insertion_yaw) @ rotation
        self.place_center = geometric.copy()
        self.place_rotation = rotation
        offset = rotation @ self.held
        goal = release - offset
        if stage == "carry":
            goal[2] += 0.065
            goal[2] = max(
                goal[2], self.registration[1][2] + BLOCK_HEIGHT + PAD_TIP + 0.049
            )
            if self._near(proprio, goal, rotation, 0.013):
                self._enter("align", step)
                return None
            elif vertical_bolt and age >= 100 and not self.transport_replanned:
                planned, planned_rotation, _ = arm(self.command)
                tracking_gap = np.linalg.norm(ee - planned)
                geometric_error = np.linalg.norm(planned - goal)
                angle_error = np.linalg.norm(
                    cv2.Rodrigues(rotation @ planned_rotation.T)[0]
                )
                if (
                    tracking_gap > 0.020
                    and geometric_error < 0.010
                    and angle_error < 0.10
                ):
                    self.transport_replanned = True
                    alternative = _insertion_yaw(
                        self.command,
                        release,
                        self.held,
                        nominal,
                        self.registration[1][2] + BLOCK_HEIGHT + PAD_TIP + 0.049,
                        avoid=self.insertion_yaw,
                    )
                    if alternative is not None:
                        self.insertion_yaw = alternative
                        self._enter("carry", step)
                        return self._hold(0.0)
        else:
            contact = goal.copy()
            if stage == "align" and self.seat != "tray":
                goal[2] += FINAL_SERVO - 0.001
            elif stage == "insert":
                # No force field is exposed by the observation schema. Limit
                # commanded lead over measured position and abort lost progress.
                goal[2] = max(goal[2], ee[2] - 0.0035)
                if self.last_insert_z is None or self.last_insert_z - ee[2] > 0.001:
                    self.last_insert_z = ee[2]
                    self.last_insert_progress_step = step
                if step - self.last_insert_progress_step >= 30:
                    self.reason = "insertion_kinematic_stall"
                    self.recovery_goal = ee + UP * 0.060
                    self._enter("recover", step)
                    return self._hold(0.0)
            at_servo = ee[2] - contact[2] <= FINAL_SERVO + 0.008
            aligned = not at_servo or self.regrasp_target is not None
            if at_servo and self.regrasp_target is None:
                aligned = self._visual_align(views, proprio, geometric)
                if not aligned:
                    if (
                        self.missing >= 7
                        and self._final_holding(proprio)
                        and np.linalg.norm(
                            (ee + actual_rotation @ self.held)[:2] - geometric[:2]
                        )
                        <= 0.010
                    ):
                        # Keep the original align skill until the 40-step trigger,
                        # rather than handing it to a parent pickup/recovery loop.
                        self.final_pending = True
                        self.force_fresh_views = True
                        self.reason = "final_placement_waiting_stall_window"
                        return self._hold(self.grip, 4)
                    if self.missing >= 7:
                        self.reason = "final_servo_evidence_lost"
                        self.recovery_goal = ee + UP * 0.060
                        self._enter("recover", step)
                        return self._hold(0.0)
                    # Only wait once at entry. Moving to the entry waypoint
                    # makes the mask/seat visible again after a missing frame.
                    if stage == "insert":
                        # Freeze vertical progress while allowing bounded XY
                        # recentring from the training mask if it is visible.
                        goal[2] = ee[2]
                    elif self.missing and ee[2] < goal[2] + 0.005:
                        return self._hold(0.0, 4)
                updated = release - rotation @ self.held
                goal[:2] = contact[:2] = updated[:2]
            if self.seat_bias is not None and self.regrasp_target is None:
                goal[:2] += self.seat_bias
                contact[:2] += self.seat_bias
            if (
                stage == "align"
                and aligned
                and self._near(proprio, goal, rotation, 0.006)
            ):
                if self.seat == "tray":
                    self.release_palm = contact
                    self._enter("release", step)
                    return self._release_open()
                self.last_insert_z = None
                self._enter("insert", step)
                return None
            if (
                stage == "insert"
                and aligned
                and self._near(proprio, contact, rotation, 0.004)
            ):
                self.release_palm = contact
                self._enter("release", step)
                return self._release_open()
        return self._motion(proprio, goal, rotation, 0.0, stage in ("align", "insert"))

    def act(self, obs, current_views, fixture_to_base_transform, act_seconds=0.0):
        step = int(obs["step"])
        self.observation_step = step
        if step != self.last_step:
            # A measured waypoint transition may use the same valid observation
            # instead of spending a full action chunk holding the old waypoint.
            for _ in range(4):
                packet = self._advance(
                    obs, current_views, fixture_to_base_transform, act_seconds
                )
                if packet is not None:
                    break
            else:
                packet = self._hold(self.grip, 4)
            self.last_packet = packet
            self.last_step = step
        return self.last_packet
