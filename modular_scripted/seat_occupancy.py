"""Project the fixed fixture seats into each camera and compare segmented occupants."""
from collections import defaultdict

import numpy as np

from .goal_assignment import SEATS, SIZE, TRAY_CENTER, _destination
from .metric_size import estimate_metric_size

CENTRES = {**SEATS, "tray": (*TRAY_CENTER, .004)}
RADIUS = dict(zip(SEATS, (.020, .028, .035, .041, .051, .060), strict=True))
RADIUS = {seat: diameter / 2 + .010 for seat, diameter in RADIUS.items()}
RADIUS["tray"] = float(np.hypot(.0475, .111)) + .010
CIRCLE = np.column_stack((np.cos(np.arange(16)*np.pi/8), np.sin(np.arange(16)*np.pi/8), np.zeros(16)))


def projected_seats(camera, shape):
    rotation = np.asarray(camera["rotation"])
    translation = np.asarray(camera["translation"])
    centre = np.array([(shape[1]-1)/2, (shape[0]-1)/2])
    result = {}
    for seat, xyz in CENTRES.items():
        points = np.vstack((xyz, np.asarray(xyz) + CIRCLE * RADIUS[seat]))
        sensor = points @ rotation.T + translation
        if np.any(sensor[:, 2] <= 0):
            continue
        pixels = sensor[:, :2] / sensor[:, 2:3] * camera["focal"] + centre
        radius = np.max(np.linalg.norm(pixels[1:] - pixels[0], axis=1))
        result[seat] = (pixels[0], radius, sensor[0, 2])
    return result


def occupants(views):
    votes = defaultdict(dict)
    for role, view in views.items():
        camera = view.get("camera_from_fixture")
        detections = [d for d in view.get("detections", ()) if d["class_name"] in SIZE and d["confidence"] >= .35]
        if camera is None or not detections:
            continue
        rois = projected_seats(camera, detections[0]["mask"].shape)
        for det in detections:
            mask = det["mask"]
            y, x = np.nonzero(mask)
            if len(x) < 12:
                continue
            for seat, (centre, radius, depth) in rois.items():
                inside = (x-centre[0])**2 + (y-centre[1])**2 <= radius**2
                overlap = np.count_nonzero(inside) / len(x)
                if overlap <= .30:
                    continue
                # One vote per camera, including its calibrated depth for
                # silhouette-size estimation; several proposals cannot add votes.
                key = (seat, det["class_name"])
                old = votes[key].get(role)
                if old is None or overlap > old[0]:
                    votes[key][role] = (overlap, camera, mask, float(det["confidence"]), depth)
    return {key: rows for key, rows in votes.items() if len(rows) >= 2}


def slots_to_fill(current_views, goal_views, current, goals):
    after, before = occupants(goal_views), occupants(current_views)
    slots = []
    for name, goal in goals.items():
        if goal.confidence < .4:
            continue
        family = name.split("_")[0]
        support = _destination(name, goal, goals, "over shank") if family in ("nut", "washer") else None
        if support is not None:
            current_relation = _destination(name, current[name], current, "over shank") if name in current else None
            if current_relation and current_relation[0] == support[0]:
                continue
            seat, xyz, pose, support_name = support
            slots.append(dict(seat_name=seat, source_class=name, metric_mm=SIZE[name],
                              target_xyz=xyz, target_pose=pose, support_class=support_name,
                              confidence=goal.confidence))
            continue
        # The large tray ROI can overlap a raised pocket in a side projection.
        # Require registered 3D membership as well as image-space overlap.
        family_seat = "hole" if family in ("bolt","washer") else "pocket"
        relation = _destination(name, goal, goals, family_seat) or _destination(name, goal, goals, "tray")
        if relation is None:
            continue
        seat, xyz, pose, _ = relation
        rows = after.get((seat,name))
        if not rows:
            continue
        current_relation = _destination(name, current[name], current, family_seat if seat != "tray" else "tray") if name in current else None
        if (seat,name) in before and current_relation and current_relation[0] == seat:
            continue
        if name in current and np.linalg.norm(current[name].xyz-goal.xyz) < .004:
            continue
        # Reference depth comes from the seat plane. The ring and nut geometry
        # refine a class only where all admitted views support the estimate.
        for_size = [(None,None,row[3],row[1],row[2]) for row in rows.values()]
        size = estimate_metric_size(family, for_size, np.asarray(CENTRES[seat]))
        identity = size["identity"] or name
        if seat.startswith(("bore_", "hex_")) and family != "washer":
            nominal = int(seat.split("_m")[1])
            if family == "bolt" and SIZE[identity] != nominal:
                continue
            if family == "nut":
                identity = f"nut_m{nominal}"
        if seat == "tray" and family == "bolt":
            standing = _destination(name, goal, goals, "standing in tray")
            if standing:
                pose = standing[2]
        slots.append(dict(seat_name=seat, source_class=identity, metric_mm=SIZE[identity],
                          target_xyz=xyz, target_pose=pose, support_class=None, confidence=goal.confidence))
    # The seat plane fixes depth even when object centroid triangulation
    # abstains. Admit a unique two-camera ROI at the matching fixture seat.
    known = {row["source_class"] for row in slots}
    possible = defaultdict(list)
    for (seat, name), rows in after.items():
        if name in known or name in goals or (seat, name) in before:
            continue
        family = name.split("_")[0]
        if seat != "tray" and seat != ("hex" if family == "nut" else "bore") + f"_m{SIZE[name]}":
            continue
        possible[name].append((seat, rows))
    for name, options in possible.items():
        if len(options) != 1:
            continue
        seat, rows = options[0]
        if seat == "tray" and name.startswith("bolt_"):
            # Standing orientation requires actual silhouette evidence.
            continue
        pose = "any" if seat == "tray" else ("flat_over_bore" if name.startswith("washer_") else "inserted")
        slots.append(dict(seat_name=seat, source_class=name, metric_mm=SIZE[name],
                          target_xyz=CENTRES[seat], target_pose=pose, support_class=None,
                          confidence=min(row[3] for row in rows.values())))
    return slots
