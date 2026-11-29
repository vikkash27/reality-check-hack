"""Focused estimator tests and offline real-render verification.

RGB mode uses only input JPEGs, a requested seat and allowed proprioception.
Render labels and scorer truth are used separately in labels mode and scoring.
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import unittest
from dataclasses import asdict
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from .goal_assignment import register_support_views
from .seat_orientation import (
    SeatPoseEvidence,
    SeatReferenceAccuracy,
    _reference_agreement,
    _view,
    assess_seat_orientation,
)
from .test_goal_assignment import label_prediction


def jpeg(im):
    b = io.BytesIO()
    Image.fromarray(cv2.cvtColor(im, cv2.COLOR_BGR2RGB)).save(
        b, format="JPEG", quality=90, subsampling=0
    )
    return cv2.imdecode(np.frombuffer(b.getvalue(), np.uint8), cv2.IMREAD_COLOR)


def prepare(root, k, name, t):
    from fixture.perception import _fixture, _fixture_vertices, _project
    from kinematics import TABLE_Z, rz
    from vision import fixture

    j = json.loads((root / "frames.json").read_text())
    prop = json.loads((root / "task.json").read_text())["proprio"]
    prop["ee_pos"] = np.array(prop["ee_pos"])
    imgs, goal = [
        {r: jpeg(cv2.imread(str(root / f["image"]))) for r, f in j[key].items()}
        for key in (k, "goal")
    ]
    reg = register_support_views(imgs, {}, goal, {}, prop)
    if reg is None:
        return {}, {}
    regcur, reggoal = reg
    enc = base64.b64encode(cv2.imencode(".png", goal["wrist"])[1]).decode()
    origin, yaw = _fixture(enc)
    verts = _fixture_vertices(origin, yaw)
    fg = fixture(goal["left"]).astype("uint8")
    cnt = max(
        cv2.findContours(fg, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0],
        key=cv2.contourArea,
    )
    x = np.array([-0.57209, 0.82018, -0.00376])
    y = np.array([-0.09034, -0.05846, 0.99419])
    axes = np.column_stack([x, y, -np.cross(x, y)])
    f = 180 / np.tan(np.deg2rad(54.9 / 2))
    eye = np.array([1.0258, 0.3027, 0.0043])
    dirs = np.column_stack(
        [np.cos(np.arange(24) * np.pi / 12), np.sin(np.arange(24) * np.pi / 12)]
    )
    hull = cv2.convexHull(cnt)[:, 0]
    observed = (hull @ dirs.T).max(0)

    def cam(q):
        return eye + q[:3] * 0.012, cv2.Rodrigues(q[3:] * 0.02)[0] @ axes, f

    def res(q):
        return (_project(verts, cam(q)) @ dirs.T).max(0) - observed

    q = np.zeros(6)
    for _ in range(8):
        e = res(q)
        jac = np.stack([(res(q + v * 0.01) - e) / 0.01 for v in np.eye(6)], axis=1)
        q -= np.linalg.solve(jac.T @ jac + np.eye(6) * 2, jac.T @ e + 2 * q)
    e, ax, f = cam(q)
    R = np.diag([1.0, -1.0, 1.0]) @ ax.T
    left = {
        "rotation": R @ rz(yaw),
        "translation": R @ (np.r_[origin, TABLE_Z] - e),
        "focal": f,
    }
    if np.median(abs(res(q))) < 4 and np.linalg.norm(q) < 7:
        for v in reg:
            v["left"] = {"camera_from_fixture": left}
    for views, images in ((regcur, imgs), (reggoal, goal)):
        for r, v in views.items():
            cam = v["camera_from_fixture"]
            pt = cam["rotation"] @ t + cam["translation"]
            uv = cam["focal"] * pt[:2] / pt[2] + [319.5, 179.5]
            im = images[r].astype("int16")
            mask = (
                (im.mean(2) > 45)
                & (np.ptp(im, axis=2) < 27)
                & (im[:, :, 0] - im[:, :, 2] >= 3)
            )
            n, ls, st, ctr = cv2.connectedComponentsWithStats(mask.astype("uint8"))
            choices = []
            for i in range(1, n):
                x, y, w, h, area = st[i]
                dist = np.linalg.norm(ctr[i] - uv)
                if (
                    28 < area < 2600
                    and w < 86
                    and h < 86
                    and dist < max(10, 0.03 * cam["focal"] / pt[2])
                ):
                    choices.append((dist, i))
            v["detections"] = []
            if len(choices) == 1:
                seed = (ls == choices[0][1]).astype("uint8")
                cs, _ = cv2.findContours(
                    seed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
                )
                hull = np.zeros_like(seed)
                cv2.fillConvexPoly(
                    hull, cv2.convexHull(max(cs, key=cv2.contourArea)), 1
                )
                full = (
                    hull.astype(bool) & (im.mean(2) > 38) & (np.ptp(im, axis=2) < 40)
                ).astype("uint8")
                full = cv2.morphologyEx(
                    full, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8)
                )
                v["detections"] = [
                    {"class_name": name, "confidence": 0.8, "mask": full}
                ]
    return regcur, reggoal


def observation(root, key, mode):
    j = json.loads((root / "frames.json").read_text())
    name = "washer_m33" if "washer" in root.name else "nut_m24"
    target = np.array(
        [0.0072, -0.0825, 0.1175]
        if name == "washer_m33"
        else [0.07735, -0.0825, 0.11575]
    )
    if mode == "rgb":
        c, g = prepare(root, key, name, target)
    else:
        c, g = [
            {r: label_prediction(root, dict(f, view=r)) for r, f in j[a].items()}
            for a in (key, "goal")
        ]
    return name, target, c, g


def score(root, key, mode, calibration=None):
    name, target, c, g = observation(root, key, mode)
    kw = {
        "xy_tolerance_m": 0.0035 if name == "nut_m24" else 0.005,
        "height_tolerance_m": 0.001,
        "tilt_tolerance_deg": 10,
        "yaw_tolerance_deg": 21.5 if name == "nut_m24" else None,
        "reference_accuracy": calibration,
    }
    assessment = assess_seat_orientation(name, c, g, target, **kw)
    data = {r: a for r, v in c.items() if (a := _view(v, name))}
    ref = {r: a for r, v in g.items() if (a := _view(v, name))}
    agreement = _reference_agreement(data, ref, target)
    # Scoring only: obtain actual physical position/normal AFTER the decision.
    j = json.loads((root / "frames.json").read_text())

    def obj(k, cls):
        return next(o for o in j[k]["wrist"]["objects"] if o["class_name"] == cls)

    part = obj(key, name)
    fixture = obj(key, "fixture")
    goal = obj("goal", name)
    center = np.asarray(fixture["world_rotation"]).T @ (
        np.asarray(part["world_position"]) - fixture["world_position"]
    )
    normal = np.asarray(part["world_rotation"])[:, 2]
    tilt = float(np.degrees(np.arccos(np.clip(abs(normal[2]), 0, 1))))
    yaw = 0.0
    if name.startswith("nut"):
        turns = [
            np.degrees(np.arctan2(x["world_rotation"][1][0], x["world_rotation"][0][0]))
            for x in [part, goal]
        ]
        yaw = abs((turns[0] - turns[1] + 30) % 60 - 30)
    xy = float(np.linalg.norm(center[:2] - target[:2]))
    z = abs(float(center[2] - target[2]))
    return dict(
        scene=root.name,
        key=key,
        mode=mode,
        name=name,
        **asdict(assessment),
        reference_match=agreement is not None,
        relative_xy_upper_m=None if agreement is None else float(agreement[1]),
        relative_z_upper_m=None if agreement is None else float(agreement[2]),
        truth_tilt_deg=tilt,
        truth_yaw_deg=yaw,
        truth_xy_m=xy,
        truth_height_m=z,
        actually_seated=bool(
            tilt < 10 and z <= 0.001 and xy <= kw["xy_tolerance_m"] and yaw <= 21.5
        ),
    )


def calibrate(rows):
    # Offline candidate stress test, never installed in the participant. The
    # guard margins cover pixel quantization in addition to observed max bias.
    # No calibration is produced if reference matching has no useful coverage.
    candidates = [
        r
        for r in rows
        if r["reason"] == "reference_matches_but_absolute_bounds_unproven"
    ]
    if len(candidates) < 8:
        return None
    return SeatReferenceAccuracy(
        0.0005
        + max(0, max(r["truth_xy_m"] - r["relative_xy_upper_m"] for r in candidates)),
        0.00035
        + max(
            0, max(r["truth_height_m"] - r["relative_z_upper_m"] for r in candidates)
        ),
        3.0 + max(r["truth_tilt_deg"] for r in candidates),
        3.0 + max(r["truth_yaw_deg"] for r in candidates),
    )


def evaluate(roots, mode):
    rows = []
    for root in roots:
        j = json.loads((root / "frames.json").read_text())
        for key in j:
            if key != "goal":
                rows.append(score(root, key, mode))
    return rows


def synthetic_views(normal=(0.0, 0.0, 1.0)):
    from .test_goal_assignment import scene

    name = "washer_m33"
    target = np.array([-0.05, 0.01, 0.04])
    normal = np.asarray(normal)
    x = np.array([0.0, 1.0, 0.0])
    y = np.cross(normal, x)
    theta = np.arange(48) * np.pi / 24
    circ = np.cos(theta)[:, None] * x + np.sin(theta)[:, None] * y
    views = scene(name, target)
    for view in views.values():
        cam = view["camera_from_fixture"]
        rings = []
        for radius in (0.03, 0.017):
            face = []
            for offset in [-0.0025, 0.0025]:
                coords = (target + radius * circ + offset * normal) @ cam[
                    "rotation"
                ].T + cam["translation"]
                face.append(
                    (
                        cam["focal"] * coords[:, :2] / coords[:, 2, None]
                        + [319.5, 179.5]
                    ).astype("float32")
                )
            rings.append(face)
        mask = np.zeros((360, 640), np.uint8)
        cv2.fillConvexPoly(
            mask, cv2.convexHull(np.rint(np.vstack(rings[0])).astype(np.int32)), 1
        )
        area, lens = cv2.intersectConvexConvex(*rings[1])
        if area > 0:
            cv2.fillConvexPoly(mask, np.rint(lens).astype(np.int32), 0)
        view["detections"][0]["mask"] = mask
    return name, target, views


class OrientationTests(unittest.TestCase):
    def assess(self, views, target, pose=None):
        return assess_seat_orientation(
            "washer_m33",
            views,
            views,
            target,
            xy_tolerance_m=0.005,
            height_tolerance_m=0.002,
            tilt_tolerance_deg=20,
            pose=pose,
        )

    def test_calibrated_multiview_pose_can_confirm(self):
        _, t, v = synthetic_views()
        p = SeatPoseEvidence(tuple(t), (0, 0, 1), 0.0004, 3.0)
        a = self.assess(v, t, p)
        self.assertEqual(a.state, "seated")
        self.assertLess(a.tilt_interval_deg[1], 10.0)
        self.assertLessEqual(a.height_upper_m, 0.001)

    def test_missing_absolute_calibration_abstains(self):
        _, t, v = synthetic_views()
        self.assertEqual(self.assess(v, t).state, "uncertain")
        self.assertEqual(
            self.assess(v, t, SeatPoseEvidence(tuple(t), (0, 0, 1), 0.0011, 3.0)).state,
            "uncertain",
        )

    def test_tilt_upper_bound_must_be_strict(self):
        _, t, v = synthetic_views()
        self.assertNotEqual(
            self.assess(
                v, t, SeatPoseEvidence(tuple(t), (0, 0, 1), 0.0004, 10.0)
            ).state,
            "seated",
        )
        self.assertNotEqual(
            self.assess(
                v, t, SeatPoseEvidence(tuple(t), (0, 0, 1), 0.0004, 12.0)
            ).state,
            "seated",
        )

    def test_occluded_or_single_view_never_confirms(self):
        _, t, v = synthetic_views()
        p = SeatPoseEvidence(tuple(t), (0, 0, 1), 0.0003, 2.0)
        v["left"]["detections"][0]["occluded"] = True
        self.assertEqual(self.assess(v, t, p).state, "uncertain")

    def test_known_height_offset_is_not_seated(self):
        _, t, v = synthetic_views()
        p = SeatPoseEvidence(tuple(t + [0, 0, 0.003]), (0, 0, 1), 0.0003, 1.0)
        self.assertEqual(self.assess(v, t, p).state, "misaligned")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--scene", nargs="+", type=Path, required=True)
    p.add_argument("--mode", choices=["rgb", "labels"], required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--calibrate-rotating", action="store_true")
    args = p.parse_args()
    rows = evaluate(args.scene, args.mode)
    calibration = {}
    heldout = []
    if args.calibrate_rotating:
        for cls in ("nut_m24", "washer_m33"):
            scenes = sorted({r["scene"] for r in rows if r["name"] == cls})
            if len(scenes) != 8:
                raise ValueError(
                    "Expected exactly eight rotating development scenes per class"
                )
            training = set(scenes[:4])
            validation = set(scenes[4:])
            cert = calibrate([r for r in rows if r["scene"] in training])
            calibration[cls] = {
                "training": sorted(training),
                "validation": sorted(validation),
                "accuracy": asdict(cert) if cert else None,
            }
            for root in args.scene:
                if root.name in validation:
                    j = json.loads((root / "frames.json").read_text())
                    heldout.extend(
                        score(root, key, args.mode, cert) for key in j if key != "goal"
                    )
    args.out.write_text(
        json.dumps(
            {"rows": rows, "calibration": calibration, "heldout": heldout}, indent=2
        )
        + "\n"
    )
