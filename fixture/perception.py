"""Register the public fixture and its movable fasteners using only camera observations.

Metric coordinates are in UR base_link. The goal capture uses the published
practice wrist pose. Current wrist images use the simultaneous measured palm pose.
"""

from functools import lru_cache

import cv2
import numpy as np
from kinematics import HOME, TABLE_Z, on_plane, right_camera, rz, wrist_camera
from registration import _silhouette_fit
from tray import detect_tray, goal_wrist_camera
from vision import decode, fixture

TOP = TABLE_Z + 0.115


def _clipped_fixture(image):
    """Recover a 230 mm top edge when the goal wrist crops exactly one end."""
    mask = fixture(image).astype(np.uint8)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    contour = max(contours, key=cv2.contourArea)
    pixels = cv2.approxPolyDP(contour, 2, True).reshape(-1, 2)
    height, width = mask.shape
    on_border = ((pixels.min(1) < 3) | (pixels[:, 0] > width - 4)
                 | (pixels[:, 1] > height - 4))
    if not on_border.any():
        return None
    best_fit, best = .85, None
    for pose in (None, HOME):
        camera = goal_wrist_camera(pose)
        points = on_plane(pixels, camera, TOP)[:, :2]
        for start in range(len(points)):
            end = (start + 1) % len(points)
            if on_border[start] == on_border[end]:
                continue
            visible, clipped = (end, start) if on_border[start] else (start, end)
            segment = points[clipped] - points[visible]
            length = np.linalg.norm(segment)
            if not .120 < length < .232:
                continue
            axis = segment / length
            midpoint = points[visible] + .115 * axis
            if axis[0] < 0:
                axis = -axis
            heading = np.arctan2(axis[1], axis[0])
            if abs(heading) > .39:
                continue
            inward = np.array([-axis[1], axis[0]])
            target = (midpoint + .1985 * inward, heading)
            fit = _silhouette_fit(contour, mask.shape, target, camera)
            if fit > best_fit:
                best_fit, best = fit, target
    return best


@lru_cache(maxsize=2)
def _fixture(goal_wrist):
    image = decode(goal_wrist)
    result = detect_tray(None, None, goal_wrist=image)
    if result is None:
        result = _clipped_fixture(image)
    if result is None:
        return None
    tray, heading = result
    yaw = heading - np.pi / 2
    rot = rz(yaw)[:2, :2]
    origin = tray + rot @ [0.0735, 0]
    return origin, yaw


def fixture_targets(obs):
    result = _fixture(obs["goal"]["wrist"])
    if result is None:
        return None
    origin, yaw = result
    rot = rz(yaw)[:2, :2]
    return {
        "hole_xy": origin + rot @ [0.0072, 0.0035],
        "pocket_xy": origin + rot @ [0.07735, 0.0775],
        "fixture_yaw": yaw,
        "pocket_yaw": yaw + np.pi / 6,
        "top_z": TOP,
    }


def _project(points, camera):
    eye, axes, f = camera
    xyz = (points - eye) @ axes
    return xyz[..., :2] / xyz[..., 2:] * [f, -f] + [319.5, 179.5]


def _fixture_vertices(origin, yaw):
    vertices = []
    for x, z in [
        (-0.125, 0.022),
        (-0.026, 0.115),
        (0.125, 0.115),
        (-0.125, 0.0),
        (0.125, 0.0),
    ]:
        for y in [-0.115, 0.115]:
            vertices.append([x, y, TABLE_Z + z])
    vertices = np.array(vertices)
    vertices[:, :2] = vertices[:, :2] @ rz(yaw)[:2, :2].T + origin
    return vertices


def _perturbed(params):
    eye, axes, focal = right_camera()
    return eye + params[:3] * 0.012, cv2.Rodrigues(params[3:] * 0.02)[0] @ axes, focal


@lru_cache(maxsize=2)
def _side_camera(goal_right, goal_wrist):
    """Fit the side-camera jitter to the cyan fixture's outer hull."""
    result = _fixture(goal_wrist)
    if result is None:
        return right_camera()
    vertices = _fixture_vertices(*result)
    mask = fixture(decode(goal_right)).astype(np.uint8)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return right_camera()
    hull = cv2.convexHull(max(contours, key=cv2.contourArea))
    # The measured hull may contain an extra vertex from the chamfer. Start
    # by matching support in multiple directions, which needs no corner IDs.
    angles = np.arange(0, 360, 5) * np.pi / 180
    dirs = np.column_stack([np.cos(angles), np.sin(angles)])
    observed = (hull.reshape(-1, 2) @ dirs.T).max(0)

    def residual(params):
        return (_project(vertices, _perturbed(params)) @ dirs.T).max(0) - observed

    params = np.zeros(6)
    for _ in range(6):
        errors = residual(params)
        jac = np.stack(
            [(residual(params + v * 0.01) - errors) / 0.01 for v in np.eye(6)], axis=1
        )
        weights = np.minimum(1.0, 2.0 / np.maximum(np.abs(errors), 0.01))
        params -= np.linalg.solve(
            jac.T @ (jac * weights[:, None]) + np.eye(6) * 3,
            jac.T @ (weights * errors) + 3 * params,
        )
    if np.median(np.abs(residual(params))) > 4.0 or np.linalg.norm(params) > 7:
        return right_camera()
    return _perturbed(params)


def _components(mask, minimum=28):
    mask = cv2.morphologyEx(
        mask.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8)
    )
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
    for idx in range(1, count):
        x, y, w, h, size = stats[idx]
        if minimum <= size <= 19000 and w > 4 and h > 4:
            y0, x0 = np.nonzero(labels[y : y + h, x : x + w] == idx)
            yield np.column_stack([x0 + x, y0 + y])


def _part_blob(obs, kind, prior):
    goal = obs["goal"]
    camera = _side_camera(goal["right"], goal["wrist"])
    img = decode(obs["images"]["right"]).astype(np.int16)
    reference = decode(goal["right"]).astype(np.int16)
    # The two target parts disappear from their starting locations in the
    # fixed goal, whereas the equally grey decoy and loose washers remain.
    mask = (
        ((img - reference).mean(2) > 19)
        & (np.ptp(img, axis=2) < 42)
        & (img.mean(2) > 116)
    )
    candidates = []
    for pixels in _components(mask, 50):
        uv = pixels.mean(axis=0)
        xy = on_plane(uv, camera, TABLE_Z + 0.018)[0, :2]
        if not (0.44 < xy[0] < 0.94 and -0.58 < xy[1] < -0.05):
            continue
        if prior is not None and np.linalg.norm(xy - prior) > 0.055:
            continue
        if kind == "nut":
            if xy[0] < 0.735 or len(pixels) < 85:
                continue
            cost = np.linalg.norm(xy - ([0.805, -0.212] if prior is None else prior))
        else:
            if xy[0] > 0.73:
                continue
            if prior is not None:
                cost = np.linalg.norm(xy - prior)
            else:
                # A misplaced shadow is usually a small splinter. The goal
                # subtraction leaves the requested bolt as a broad component.
                cost = -min(len(pixels), 550) / 10000
        candidates.append((cost, pixels))
    if candidates:
        return min(candidates, key=lambda row: row[0])[1], camera
    return None


def _wrist_blob(obs, kind, prior):
    camera = wrist_camera(obs["proprio"])
    if np.linalg.norm(np.asarray(obs["proprio"]["ee_pos"][:2]) - prior) > 0.16:
        return None
    img = decode(obs["images"]["wrist"]).astype(np.int16)
    mask = (img.mean(2) > 106) & (np.ptp(img, axis=2) < 44)
    candidates = []
    for pixels in _components(mask):
        xy = on_plane(pixels.mean(0), camera, TABLE_Z + 0.018)[0, :2]
        dist = np.linalg.norm(xy - prior)
        if (
            dist > 0.047
            or pixels.min(0).min() <= 1
            or (pixels.max(0) >= [638, 358]).any()
        ):
            continue
        pts = on_plane(pixels, camera, TABLE_Z + 0.018)[:, :2]
        ext = np.sqrt(np.maximum(np.linalg.eigvalsh(np.cov(pts.T)), 0)) * 3.46
        if 0.009 < ext[0] < 0.065 and 0.024 < ext[1] < 0.082:
            candidates.append((dist, pixels))
    if candidates:
        return min(candidates, key=lambda row: row[0])[1], camera
    return None


def _nut_model():
    # Chamfered outer hex of the ISO 4032 M30. Its flat normals lie at k*60°.
    rings = []
    for height, radius in [
        (-0.0128, 0.0225),
        (-0.0095, 0.046 / np.sqrt(3)),
        (0.0095, 0.046 / np.sqrt(3)),
        (0.0128, 0.0225),
    ]:
        angles = np.pi / 6 + np.arange(6) * np.pi / 3
        rings.extend(
            np.column_stack(
                [radius * np.cos(angles), radius * np.sin(angles), np.full(6, height)]
            )
        )
    return np.array(rings)


def _bolt_model():
    rings = []
    for x, rad, n in [
        (-0.030, 0.0073, 12),
        (0.020, 0.008, 12),
        (0.020, 0.024 / np.sqrt(3), 6),
        (0.029, 0.024 / np.sqrt(3), 6),
        (0.030, 0.0115, 6),
    ]:
        a = np.arange(n) * 2 * np.pi / n
        rings.extend(np.column_stack([np.full(n, x), rad * np.cos(a), rad * np.sin(a)]))
    return np.array(rings)


@lru_cache(maxsize=2)
def _templates(kind):
    rows, poses, headings, heights = [], [], [], []
    for pose in ("lying", "on_edge") if kind == "nut" else ("lying", "leaning"):
        if kind == "nut":
            points = _nut_model()
            if pose == "lying":
                angles = np.deg2rad(np.arange(-30, 30, 2))
                height = 0.0128
            else:
                # Turn one flat onto the table. Yaw now denotes the through
                # hole axis, with 180-degree symmetry.
                points = np.column_stack([points[:, 2], points[:, 1], -points[:, 0]])
                angles = np.deg2rad(np.arange(-90, 90, 4))
                height = 0.023
        else:
            points = _bolt_model()
            pitch = 0.08 if pose == "lying" else -1.0
            c, s = np.cos(pitch), np.sin(pitch)
            points = points @ np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
            angles = np.deg2rad(np.arange(-180, 180, 4))
            height = 0.0103 if pose == "lying" else 0.0315
        for a in angles:
            rows.append(points @ rz(a).T)
            headings.append(a if kind == "nut" else a + np.pi)
            heights.append(height + TABLE_Z)
            poses.append(pose)
    return np.array(rows), np.array(poses), np.array(headings), np.array(heights)


_DIRECTIONS = np.column_stack(
    [np.cos(np.arange(20) * np.pi / 20), np.sin(np.arange(20) * np.pi / 20)]
)


def _fit(pixels, camera, kind, source, obs, nut_size=30):
    rim_radius, half_height = .0135, .0128
    if kind == "nut" and nut_size != 30:
        from kit_choice import NUT_MM, nut_templates
        verts, poses, headings, heights = nut_templates(nut_size)
        rim_radius *= nut_size / 30
        half_height = NUT_MM[nut_size][1] / 2000
    else:
        verts, poses, headings, heights = _templates(kind)
    hull = cv2.convexHull(pixels.astype("f")).reshape(-1, 2)
    supports = hull @ _DIRECTIONS.T
    lower, upper = supports.min(0), supports.max(0)
    uv = (hull.min(0) + hull.max(0)) / 2
    # For each possible pose, translate the model until its projected box is
    # centred at the observation. Then score every orientation by silhouette.
    xyz = on_plane(uv, camera, heights)
    for _ in range(2):
        projected = _project(verts + xyz[:, None, :], camera)
        uv_offset = uv - (projected.min(1) + projected.max(1)) / 2
        xyz = on_plane(_project(xyz, camera) + uv_offset, camera, heights)
    projected = _project(verts + xyz[:, None, :], camera)
    boundary = projected @ _DIRECTIONS.T
    err = (np.abs(boundary.max(1) - upper) + np.abs(boundary.min(1) - lower)).mean(1)
    if kind == "nut":
        # The M30's circular opening distinguishes a nut standing on a flat
        # from a face-up nut with nearly the same projected outer silhouette.
        image = decode(obs["images"]["wrist" if source == "wrist" else "right"])
        edges = cv2.Canny(image, 38, 90)
        distance = cv2.distanceTransform(255 - edges, cv2.DIST_L2, 3)
        a = np.arange(36) * np.pi / 18
        rim = np.column_stack(
            [rim_radius * np.cos(a), rim_radius * np.sin(a), np.zeros_like(a)]
        )
        normal = np.column_stack(
            [np.cos(headings), np.sin(headings), np.zeros(len(poses))]
        )
        normal[poses == "lying"] = [0, 0, 1]
        sign = np.sign(np.sum((camera[0] - xyz) * normal, axis=1))
        planar = np.einsum("pij,kj->pki", np.array([rz(a) for a in headings]), rim)
        upright = np.column_stack([np.zeros_like(a), rim[:, 1], -rim[:, 0]])
        planar[poses == "on_edge"] = np.einsum(
            "pij,kj->pki",
            np.array([rz(a) for a in headings[poses == "on_edge"]]),
            upright,
        )
        rim_world = (
            xyz[:, None, :] + planar + (half_height * normal * sign[:, None])[:, None, :]
        )
        pix = np.rint(_project(rim_world, camera)).astype(int)
        err += 1.6 * np.minimum(
            5, distance[np.clip(pix[:, :, 1], 0, 359), np.clip(pix[:, :, 0], 0, 639)]
        ).mean(1)
    if kind == "bolt":
        # A leaning bolt touches the block. Reject implausible fits of a
        # truncated flat silhouette to a standing bolt far from its support.
        result = _fixture(obs["goal"]["wrist"])
        if result:
            origin, yaw = result
            local = (xyz[:, :2] - origin) @ rz(yaw)[:2, :2]
            lean = poses == "leaning"
            # The M16 can lean against the outer tall face at local x=125
            # mm. Its tip rim touches that face and its head touches the desk.
            # These contacts constrain the pose when the silhouette is occluded.
            stand_x = 0.125 + 0.030 * np.cos(1.0) + 0.008 * np.sin(1.0)
            along = np.maximum(np.abs(local[:, 1]) - 0.115, 0.0)
            off_face = np.hypot(local[:, 0] - stand_x, along)
            heading_err = np.abs(
                np.arctan2(
                    np.sin(headings - yaw - np.pi), np.cos(headings - yaw - np.pi)
                )
            )
            err[lean] += 180 * off_face[lean] + 3 * heading_err[lean]
            near_face = (off_face < 0.017) & (np.abs(local[:, 1]) < 0.115)
            err[lean & near_face] -= 4
            local[lean, 0] = stand_x
            xyz[lean, :2] = local[lean] @ rz(yaw)[:2, :2].T + origin
            headings = np.where(lean, yaw + np.pi, headings)
    index = int(err.argmin())
    evidence = {}
    if nut_size != 30:
        evidence = {"error_px": float(err[index]),
                    "margin_px": float(err[poses != poses[index]].min() - err[index])}
    return {
        **evidence,
        "xy": xyz[index, :2],
        "yaw": float(headings[index]),
        "pose": str(poses[index]),
        "source": source,
    }


def locate_part(obs, kind, prior=None):
    """Estimate part body centre and heading. Bolt yaw points head to tip.

    For a flat nut yaw is a flat normal modulo 60 degrees. For an edge nut
    it is the horizontal through-hole axis modulo 180 degrees.
    """
    if kind not in ("nut", "bolt"):
        raise ValueError("kind must be nut or bolt")
    if prior is not None:
        detection = _wrist_blob(obs, kind, np.asarray(prior))
        if detection is not None:
            return _fit(*detection, kind, "wrist", obs)
    detection = _part_blob(obs, kind, prior)
    if detection is None:
        return None
    return _fit(*detection, kind, "side", obs)
