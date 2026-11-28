"""Single nut placement using measured kit sizes and the registered public fixture."""
from functools import lru_cache
import re

import numpy as np

from fastener_goals import grounding
from fixture import perception
from kinematics import TABLE_Z, rz
from vision import decode

# Public fixture_v3.json pocket centres, millimetres relative to the footprint centre.
POCKET_Y = {24: -82.5, 30: 77.5, 36: -5.0}
# Across flats and heights from the published ISO 4032 fastener manifest.
NUT_MM = {12: (18, 10.8), 16: (24, 14.8), 20: (30, 18), 24: (36, 21.5),
          30: (46, 25.6), 36: (55, 31)}
REQUEST = re.compile(
    r"(?:place|seat|put|insert) the (?:"
    r"(?P<size>m24|m30|m36|smaller|larger) nut|nut (?P<distance>nearer|farther from) the tray)"
    r" (?:in|into) (?:its matching|the matching) (?:hex )?pocket"
)


def request(text):
    match = REQUEST.fullmatch(" ".join(text.lower().rstrip(".! ").split()))
    return (match["size"] or match["distance"]) if match else None


def tray_from_registration(wrist):
    registered = perception._fixture(wrist)
    if registered is None:
        return None
    origin, yaw = registered
    return origin + rz(yaw)[:2, :2] @ [-.0735, 0], yaw + np.pi / 2


@lru_cache(maxsize=len(NUT_MM))
def nut_templates(size):
    width, height = NUT_MM[size]
    verts, poses, headings, heights = perception._templates("nut")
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
    return scaled, poses, headings, z


@lru_cache(maxsize=1)
def kit_models():
    rows = list(grounding.models())
    for size in NUT_MM:
        if size == 30:
            continue
        scaled, _, _, z = nut_templates(size)
        rows.append(("nut", size, scaled[::3], z[::3]))
    return tuple(rows)


def choose(selector, inventory, tray_xy):
    nuts = [c for c in inventory if c.kind == "nut"]
    if selector in ("nearer", "farther from", "larger", "smaller"):
        if len(nuts) < 2:
            return None
        distance = selector in ("nearer", "farther from")
        ranked = sorted(nuts, key=lambda c: np.linalg.norm(c.xy - tray_xy) if distance else c.size,
                        reverse=selector in ("farther from", "larger"))
        if distance:
            if abs(np.linalg.norm(ranked[0].xy - tray_xy) - np.linalg.norm(ranked[1].xy - tray_xy)) < .025:
                return None
        elif ranked[0].size == ranked[1].size:
            return None
        nuts = ranked[:1]
    else:
        nuts = [c for c in nuts if c.size == int(selector[1:])]
    if len(nuts) == 1 and nuts[0].changed > .55 and nuts[0].size in POCKET_Y:
        return nuts[0]
    return None


def pocket_evidence(obs, camera, origin, yaw, size):
    # Require newly visible neutral material where the requested pocket lies.
    # Compare all three pockets to reject a counterfactual destination.
    current = decode(obs["images"]["right"]).astype(float)
    goal = decode(obs["goal"]["right"]).astype(float)
    changed = ((goal - current).mean(2) > 18) & (np.ptp(goal, axis=2) < 48)
    rotation = rz(yaw)[:2, :2]
    scores = {}
    positions = {}
    for n, y_mm in POCKET_Y.items():
        xy = origin + rotation @ (np.array([77.35, y_mm]) / 1000)
        positions[n] = xy
        uv = perception._project(np.r_[xy, perception.TOP + .009], camera)
        u, v = np.rint(uv).astype(int)
        patch = changed[max(0, v-8):max(0, v+9), max(0, u-8):max(0, u+9)]
        scores[n] = float(patch.mean()) if patch.size else 0.
    if scores[size] < .15 or scores[size] < max(v for n, v in scores.items() if n != size) + .10:
        return None
    return positions[size]


def nut_placement(obs, selector):
    wrist = obs["goal"]["wrist"]
    registration = perception._fixture(wrist)
    if registration is None:
        return [], [], "fixture unobserved"
    origin, yaw = registration
    inventory, camera = grounding.inventory(obs, outlines=kit_models())
    source = choose(selector, inventory, tray_from_registration(wrist)[0])
    if source is None:
        return [], inventory, "nut size or position unresolved"
    target = pocket_evidence(obs, camera, origin, yaw, source.size)
    if target is None:
        return [], inventory, "goal pocket unconfirmed"
    pose = perception._fit(source.pixels, camera, "nut", "side", obs, nut_size=source.size)
    if source.size == 30:
        pose["xy"] = source.xy.copy()
    placement = grounding.Placement("nut", f"hex_m{source.size}", pose, source, target,
                                    yaw + np.pi / 6, perception.TOP)
    return [placement], inventory, None


def wrist_pose(obs, prior, size):
    """Require a fresh local size-matched rim or a decisive silhouette and bore fit."""
    from fixture.nut import flat_rim

    detection = perception._wrist_blob(obs, "nut", prior)
    if detection is None:
        return None
    pose = perception._fit(*detection, "nut", "wrist", obs, nut_size=size)
    if np.linalg.norm(pose["xy"] - prior) > .035:
        return None
    width, height = np.array(NUT_MM[size]) / 1000
    rim = flat_rim(obs, pose["xy"], width, height)
    if rim is not None and np.linalg.norm(rim[0] - pose["xy"]) < .009:
        return dict(pose, pose="lying", xy=rim[0], yaw=rim[1])
    if pose["error_px"] <= 4.0 and pose["margin_px"] >= 1.0:
        return pose
    return None
