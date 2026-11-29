"""Offline reset diagnostic. In RGB mode every observer input comes from images.

Run with the frozen participant export and organiser SDK on PYTHONPATH.
The labels mode supplies exact rendered 2-D masks; no pose or camera is copied.
The optional ONNX mode takes an actual segmentation file and never uses labels.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import io
import json
import unittest
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from .goal_assignment import (
    PART_PATTERN,
    THICKNESS,
    _attach_support,
    _candidates,
    _project_support,
    _support_pixels,
    ground_support_views,
    infer_assignments,
    observe_standing_support,
    register_support_views,
)
from .perception import CLASSES, decode_segment, preprocess


def _wire(image):
    return base64.b64encode(cv2.imencode(".png", image)[1]).decode("ascii")


def rgb_sources(images, current, text):
    """Existing frozen RGB outline classifier; bolt supports are resolved separately."""
    from fastener_goals.grounding import inventory
    from fixture.perception import _fixture
    from kinematics import rz

    wires = {
        kind: {r: _wire(im) for r, im in views.items()}
        for kind, views in images.items()
    }
    candidates, _ = inventory({"images": wires["current"], "goal": wires["goal"]})
    origin, yaw = _fixture(wires["goal"]["wrist"])
    view = current["wrist"]
    cam = view["camera_from_fixture"]
    components = _support_pixels(view, images["current"]["wrist"], rgb_components=True)
    for c in candidates:
        name = f"{c.kind}_m{c.size}"
        if (
            name not in THICKNESS
            or c.changed < 0.6
            or c.error_px > 2.5
            or c.kind not in text.lower()
        ):
            continue
        xy = rz(yaw)[:2, :2].T @ (c.xy - origin)
        uv = _project_support(np.array([[*xy, THICKNESS[name] / 2]]), cam)[0]
        near = [part for part in components if np.linalg.norm(uv - part[0]) < 15]
        if len(near) != 1:
            continue
        _, (x, y, w, h), pixels, _ = near[0]
        wrist = np.zeros((360, 640), bool)
        wrist[y : y + h, x : x + w] = pixels
        right = np.zeros((360, 640), bool)
        right[c.pixels[:, 1], c.pixels[:, 0]] = True
        for role, mask in (("wrist", wrist), ("right", right)):
            x, y, w, h = cv2.boundingRect(mask.astype(np.uint8))
            current[role]["detections"].append(
                {
                    "class_name": name,
                    "class_id": CLASSES.index(name),
                    "confidence": 1 - c.error_px / 8,
                    "mask": mask,
                    "box_xyxy": [x, y, x + w, y + h],
                }
            )


def score(root, row, mode, session, damage):
    image = {k: {} for k in ("current", "goal")}
    views = {k: {} for k in image}
    jpeg_hashes = {}
    for f in row["frames"]:
        k, r = f["role"], f["view"]
        with Image.open(root / f["image"]) as rgb:
            encoded = io.BytesIO()
            rgb.convert("RGB").save(
                encoded,
                format="JPEG",
                quality=90,
                subsampling=0,
                optimize=False,
                progressive=False,
            )
        payload = encoded.getvalue()
        jpeg_hashes[("images" if k == "current" else "goal") + "." + r] = (
            hashlib.sha256(payload).hexdigest()
        )
        image[k][r] = cv2.imdecode(np.frombuffer(payload, np.uint8), cv2.IMREAD_COLOR)
        dets = []
        if mode == "labels":
            mask = cv2.imread(str(root / f["instance_mask"]), cv2.IMREAD_UNCHANGED)
            for o in f["objects"]:
                if o["visible_pixels"]:
                    dets.append(
                        {
                            "class_name": o["class_name"],
                            "class_id": o["class_id"],
                            "confidence": 1.0,
                            "mask": mask == o["instance_id"],
                            "box_xyxy": o["bbox_xyxy"],
                        }
                    )
        elif mode == "onnx":
            outputs = session.run(
                None, {session.get_inputs()[0].name: preprocess(image[k][r])}
            )
            dets = decode_segment(outputs)
        views[k][r] = {
            "detections": dets,
            "camera_from_fixture": None,
            "fixture_keypoints": None,
        }

    text = row["instruction"]
    # Probe a support relation deliberately on negative scenes, regardless of
    # the actual goal. The observer must reject a bare/absent support.
    if "shank" not in text.lower() and "onto the m30 bolt" not in text.lower():
        text = "Put the nut onto the standing bolt."
    if damage == "bare_goal":
        image["goal"] = {k: v.copy() for k, v in image["current"].items()}
        views["goal"] = {
            k: dict(v, detections=list(v["detections"]))
            for k, v in views["current"].items()
        }
    if damage == "contradictory_support" and mode != "rgb":
        for v in views["goal"].values():
            for det in v["detections"]:
                if det["class_name"].startswith("bolt_"):
                    det["class_name"] = (
                        "bolt_m16x50"
                        if det["class_name"] != "bolt_m16x50"
                        else "bolt_m24x70"
                    )
                    det["class_id"] = CLASSES.index(det["class_name"])
    if damage == "missing_support" and mode != "rgb":
        for v in views["current"].values():
            v["detections"] = [
                d for d in v["detections"] if not d["class_name"].startswith("bolt_")
            ]
    registered = register_support_views(
        image["current"], views["current"], image["goal"], views["goal"]
    )
    plan = []
    support = None
    if registered is not None:
        current, goals = registered
        if mode == "rgb":
            rgb_sources(image, current, text)
            # The shadow provider emits real, image-derived masks. Call the
            # production mask-only matcher again with precisely that interface.
            shadow = observe_standing_support(
                image["current"], current, rgb_components=True
            )
            if shadow:
                merged = _attach_support(current, shadow)
                if merged is not None:
                    current = merged
        names = {d["class_name"] for v in current.values() for d in v["detections"]}
        subject = PART_PATTERN.search(text.lower())
        choices = _candidates(subject[1], text.lower(), {}, names) if subject else []
        if len(choices) == 1 and choices[0] in THICKNESS:
            seen = ground_support_views(
                image["current"],
                current,
                image["goal"],
                goals,
                source_class=choices[0],
            )
            if seen:
                current, goals, support = seen
                plan = infer_assignments(text, current, goals)

    # Only here do we inspect ground truth to score the inference.
    positive = (
        row["task_id"]
        in ("ours_washer_on_b24", "ours_washer_on_b30", "diag_nut_on_b30")
        and damage == "none"
    )
    obj = next(
        (o for o in row["frames"][0]["objects"] if o["class_name"].startswith("bolt_")),
        None,
    )
    predicted = [(a.source_class, a.support_class) for a in plan]
    expected_source = "nut_m30" if row["task_id"] == "diag_nut_on_b30" else "washer_m33"
    exact = positive and predicted == [(expected_source, obj["class_name"])]
    status = "correct" if exact else "wrong" if plan else "abstain"
    error = None
    if obj and support:
        ep = row["episode"]["fixture"]
        c, s = np.cos(ep["yaw"]), np.sin(ep["yaw"])
        xy = np.array([[c, s], [-s, c]]) @ (
            np.array(obj["world_position"][:2]) - [ep["x"], ep["y"]]
        )
        error = float(np.linalg.norm(xy - support.base_xyz[:2]) * 1000)
    return {
        "task": row["task_id"],
        "seed": row["seed"],
        "positive": positive,
        "jpeg_sha256": jpeg_hashes,
        "registered": registered is not None,
        "support": support.class_name if support else None,
        "axis_error_mm": error,
        "plan": predicted,
        "status": status,
    }


class SupportObserverTests(unittest.TestCase):
    def test_mask_required_in_production_and_missing_side_abstains(self):
        from .goal_assignment import _support_template, observe_standing_support
        from .test_goal_assignment import scene

        setup = scene("nut_m24", (0.1, -0.15, 0.02))
        views = {"wrist": setup["left"], "right": setup["right"]}
        images = {k: np.zeros((360, 640, 3), np.uint8) for k in views}
        target = np.array([0.15, -0.18, 0.0])
        for role, view in views.items():
            _, (x, y, w, h), part = _support_template(
                target, "bolt_m24x70", view["camera_from_fixture"]
            )
            mask = np.zeros((360, 640), bool)
            mask[y : y + h, x : x + w] = part
            view["detections"] = [
                {"class_name": "bolt_m24x70", "confidence": 0.9, "mask": mask}
            ]
            images[role][mask] = 190
        obs = observe_standing_support(images, views)
        self.assertIsNotNone(obs)
        self.assertEqual(obs.class_name, "bolt_m24x70")
        np.testing.assert_allclose(obs.base_xyz[:2], target[:2], atol=0.004)
        views["right"]["detections"] = []
        self.assertIsNone(observe_standing_support(images, views))

    def test_bare_goal_cannot_confirm_added_ring(self):
        from .goal_assignment import StandingSupport, _added_material
        from .test_goal_assignment import scene

        views = scene("nut_m24", (0.1, -0.15, 0.02))
        images = {k: np.full((360, 640, 3), 150, np.uint8) for k in views}
        support = StandingSupport("bolt_m24x70", (0.1, -0.15, 0.0), 0.9, {})
        self.assertFalse(
            _added_material(images, images, views, views, support, "washer_m33")
        )


def render_diagnostic_nuts(cfg, out):
    """Photographic diagnostic only; the native task scorer rejects nut-on-bolt."""
    from dataclasses import asdict

    import mujoco
    from rc_engine.tasks.fixture import FIXTURE_SPEC

    from data_pipeline.modular_perception.capture import (
        CAMERAS,
        capture_frame,
        fixture_anchors,
        object_registry,
        task_environment,
        write_json,
    )

    base = next(
        t
        for t in json.loads((cfg / "ours_coverage.json").read_text())["tasks"]
        if t["task_id"] == "ours_washer_on_b30"
    )
    t = json.loads(
        json.dumps(base)
        .replace("washer_m33", "nut_m30")
        .replace("ours_washer_on_b30", "diag_nut_on_b30")
    )
    t["clutter"] = []
    bolt, nut = [p["id"] for p in t["parts"]]
    t["goals"] = [{"part": nut, "seat": "tray"}]
    t["instructions"] = ["Put the M30 nut onto the M30 bolt."]
    out.mkdir(exist_ok=False)
    for sub in [
        "masks",
        "segment/images/test",
        "segment/labels/test",
        "pose/images/test",
        "pose/labels/test",
    ]:
        (out / sub).mkdir(parents=True)
    env, _task = task_environment(t, cfg)
    rows = []
    for seed in range(900030, 900038):
        env.reset(seed, options={"profile": "eval"})
        g = env._goal_data
        boltpos, _ = env.part_pose(bolt, env.data)
        g.qpos[env.part_qpos[bolt] : env.part_qpos[bolt] + 7] = env.data.qpos[
            env.part_qpos[bolt] : env.part_qpos[bolt] + 7
        ]
        g.qpos[env.part_qpos[nut] : env.part_qpos[nut] + 7] = [
            *boltpos[:2],
            0.0187 + 0.0256 / 2,
            1,
            0,
            0,
            0,
        ]
        mujoco.mj_forward(env.model, g)
        reg, geom = object_registry(env)
        names, anchors = fixture_anchors(FIXTURE_SPEC)
        frames = []
        for role, data in [("current", env.data), ("goal", g)]:
            for view in CAMERAS:
                f = capture_frame(
                    env,
                    data,
                    view,
                    reg,
                    geom,
                    anchors,
                    names,
                    out,
                    f"{seed}-{role}-{view}",
                    "test",
                )
                frames.append(dict(f, role=role, view=view))
        rows.append(
            {
                "task_id": t["task_id"],
                "instruction": t["instructions"][0],
                "seed": seed,
                "episode": asdict(env.episode),
                "frames": frames,
            }
        )
    write_json(out / "records.json", rows)
    write_json(out / "task.json", t)
    env.close()
    return len(rows)


if __name__ == "__main__":
    from collections import Counter

    a = argparse.ArgumentParser()
    a.add_argument("--shard", type=Path, nargs="+", required=True)
    a.add_argument("--mode", choices=["rgb", "labels", "onnx"], required=True)
    a.add_argument("--segment", type=Path)
    a.add_argument(
        "--damage",
        choices=["none", "bare_goal", "missing_support", "contradictory_support"],
        default="none",
    )
    a.add_argument("--out", type=Path, required=True)
    args = a.parse_args()
    if (
        args.damage in ("missing_support", "contradictory_support")
        and args.mode == "rgb"
    ):
        a.error("missing_support deletes segmentation masks and requires mask input")
    session = None
    if args.mode == "onnx":
        import onnxruntime as ort

        if args.segment is None:
            a.error("--segment is required in onnx mode")
        session = ort.InferenceSession(
            str(args.segment), providers=["CPUExecutionProvider"]
        )
    rows = [
        score(root, r, args.mode, session, args.damage)
        for root in args.shard
        for r in json.loads((root / "records.json").read_text())
    ]
    result = {"mode": args.mode, "damage": args.damage, "rows": rows}
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    print(
        {
            str(k): v
            for k, v in Counter((r["positive"], r["status"]) for r in rows).items()
        }
    )
