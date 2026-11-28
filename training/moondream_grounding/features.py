"""Score the same RGB-derived proposals in every arm. No evaluator state enters."""

import base64
from functools import lru_cache
import numpy as np

from .constants import CAMERAS
from .request import parse, token

# Positions in the published fixture_v3.json, metres from registered origin.
SEAT_OFFSETS = {
    "tray": (-.0735, 0), "hex_m24": (.07735, -.0825),
    "hex_m30": (.07735, .0775), "hex_m36": (.07735, -.005),
    "bore_m16": (.0072, .0035), "bore_m24": (.0072, .086), "bore_m30": (.0072, -.0825),
}


def left_camera():
    x = np.array([-.57209, .82018, -.00376])
    y = np.array([-.09034, -.05846, .99419])
    return np.array([1.0258, .3027, .0043]), np.column_stack([x, y, -np.cross(x, y)]), 180 / np.tan(np.deg2rad(54.9 / 2))


def point_rows(visions, frames, prompt):
    rows = {}
    key = token(prompt)
    for view, frame in frames.items():
        inference = visions.get(frame, {}).get(key)
        raw = inference["value"]["points"] if inference else []
        if raw:
            x, y = raw[0]["x"], raw[0]["y"]
            if 0 <= x <= 1 and 0 <= y <= 1:
                rows[view] = np.array([640*x, 360*y])
    return rows


def projected_points(points, cameras):
    from fixture.perception import _project

    result = {}
    points = np.atleast_2d(points)
    for view, camera in cameras.items():
        eye, axes, _ = camera
        ahead = ((points - eye) @ axes)[:, 2] > .01
        uv = _project(points[ahead], camera)
        uv = uv[(uv[:, 0] >= 0) & (uv[:, 0] < 640) & (uv[:, 1] >= 0) & (uv[:, 1] < 360)]
        if len(uv):
            result[view] = uv
    return result


def support(points, projections, spread):
    scores = []
    for view in CAMERAS:
        if view not in points or view not in projections:
            continue
        distance = float(np.linalg.norm(projections[view] - points[view], axis=1).min())
        scores.append(np.exp(-.5 * (distance / spread) ** 2))
    return [float(max(scores, default=0)), float(sum(scores)/3)]


def relative_scores(candidates, requested, tray):
    if len(candidates) < 2 or (tray is None and requested in ("nearer", "farther")):
        return [.5] * len(candidates)
    if requested in ("smaller", "larger"):
        values = np.array([c.size for c in candidates], dtype=float)
        tolerance = 1.
    else:
        values = np.array([np.linalg.norm(c.xy - tray) for c in candidates])
        tolerance = .025
    if requested in ("nearer", "smaller"):
        values = -values
    if np.ptp(values) < tolerance:
        return [.5] * len(candidates)
    return [1. if x > values.max() - tolerance else 0. for x in values]


def patch_score(mask, coordinates, radius):
    scores = []
    for x, y in np.rint(coordinates).astype(int):
        patch = mask[max(0, y-radius):y+radius+1, max(0, x-radius):x+radius+1]
        if patch.size:
            scores.append(float(patch.mean()))
    return max(scores, default=0.)


def extract(observation, root, visions):
    from fastener_goals import grounding
    from fixture import perception
    from kinematics import TABLE_Z, rz, wrist_camera
    from kit_choice import kit_models
    from tray import goal_wrist_camera
    from vision import decode

    request = parse(observation["instruction"])

    @lru_cache(maxsize=6)
    def wire(frame):
        return base64.b64encode((root / frame).read_bytes()).decode("ascii")

    obs = dict(instruction=observation["instruction"], proprio=observation["proprio"],
               **{phase: {view: wire(frame) for view, frame in observation[phase].items()}
                  for phase in ("images", "goal")})
    inv, right = grounding.inventory(obs, outlines=kit_models())
    registered = perception._fixture(obs["goal"]["wrist"])
    origin, yaw = registered if registered is not None else (None, None)
    xy = {} if origin is None else {seat: origin + rz(yaw)[:2,:2] @ offset
                                    for seat, offset in SEAT_OFFSETS.items()}
    left = left_camera()
    source_cameras = {"right": right, "left": left, "wrist": wrist_camera(obs["proprio"])}
    goal_cameras = {"right": right, "left": left, "wrist": goal_wrist_camera()}
    source_points = point_rows(visions, observation["images"], request.source_prompt)
    seat_points = point_rows(visions, observation["goal"], request.seat_prompt)
    source_candidates = [row for row in inv if row.kind == request.kind]
    source_rows, seat_rows = [], []
    for row, selector in zip(source_candidates, relative_scores(source_candidates, request.selector, xy.get("tray"))):
        heights = [.010, .025, .042] if request.kind == "nut" else [.010, .030, .064]
        projections = projected_points([np.r_[row.xy, TABLE_Z+z] for z in heights], source_cameras)
        projections["right"] = np.atleast_2d(row.pixels.mean(0))
        points = support(source_points, projections, 27.)
        source_rows.append(dict(xy=row.xy.tolist(), size=row.size,
            features=[row.changed, row.left_support, selector, max(0., 1.-row.error_px/4), *points]))
    diff_masks = {}
    for view in ("right", "left"):
        current = decode(obs["images"][view]).astype(np.int16)
        goal = decode(obs["goal"][view]).astype(np.int16)
        diff_masks[view] = ((goal-current).mean(2) > 18) & (np.ptp(goal, axis=2) < 48) & (goal.mean(2) > 95)
    for seat, center in xy.items():
        if seat == "tray":
            heights = [TABLE_Z+.016, TABLE_Z+.032]
            positions = [center + rz(yaw)[:2,:2] @ [0, dy] for dy in (-.039, 0, .039)]
        else:
            heights = [perception.TOP+.004, perception.TOP+.022]
            positions = [center]
        projections = projected_points([np.r_[pos, z] for pos in positions for z in heights], goal_cameras)
        diff = {view: patch_score(diff_masks[view], projections[view], 10)
                if view in projections else 0. for view in diff_masks}
        points = support(seat_points, projections, 22.)
        seat_rows.append(dict(seat=seat, features=[diff["right"], diff["left"], *points]))
    return request, source_rows, seat_rows, source_points, seat_points
