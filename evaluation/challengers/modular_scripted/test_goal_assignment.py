"""Unit tests and offline, labelled RGB evaluation for the assignment component.

Run this module with --shard paths to score a capture.py panel; --weights
switches both input heads to the actual offline Perception checkpoint pair.
"""

from __future__ import annotations

import argparse
import json
import unittest
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

from .goal_assignment import SEATS, _localize, infer_assignments
from .perception import CLASSES, Perception, register_fixture


def label_prediction(root, frame):
    # Pixel labels only. Use visible (2) landmarks; occluded coordinates stay out.
    key = frame["keypoints"]
    points = np.column_stack((key["xy"], np.asarray(key["visibility"]) == 2))
    role = frame["view"]
    focal = 180 / np.tan(np.deg2rad((61.1 if role == "wrist" else 54.9) / 2))
    camera = register_fixture(points, key["fixture_local_m"], focal)
    image = cv2.imread(str(root / frame["instance_mask"]), cv2.IMREAD_UNCHANGED)
    detections = []
    for obj in frame["objects"]:
        mask = image == obj["instance_id"]
        if not mask.any():
            continue
        detections.append(
            {
                "class_name": obj["class_name"],
                "class_id": obj["class_id"],
                "box_xyxy": obj["bbox_xyxy"],
                "confidence": 1.0,
                "mask": mask,
            }
        )
    return {
        "detections": detections,
        "fixture_keypoints": points,
        "camera_from_fixture": camera,
    }


def score_shard(root, model=None, damage="none"):
    task = json.loads((root / "task.json").read_text())
    rows = []
    for row in json.loads((root / "records.json").read_text()):
        definition = dict(task)
        if task.get("variants"):
            definition.update(task["variants"][row["variant"]])
        parts = {part["id"]: part["part"] for part in definition["parts"]}
        expected = []
        for goal in definition["goals"]:
            name = parts[goal["part"]]
            seat = goal.get("seat") or "on:" + parts[goal["on"]]
            pose = (
                "standing_on_head"
                if goal.get("pose") == "standing"
                else "any"
                if seat == "tray"
                else "over_shank"
                if seat.startswith("on:")
                else "flat_over_bore"
                if name.startswith("washer")
                else "inserted"
            )
            expected.append((name, seat, pose, parts.get(goal.get("on"))))
        views = {"current": {}, "goal": {}}
        for f in row["frames"]:
            prediction = (
                model.predict(cv2.imread(str(root / f["image"])), f["view"])
                if model is not None
                else label_prediction(root, f)
            )
            views[f["role"]][f["view"]] = prediction
        instruction = row["instruction"]
        if damage == "missing_current":
            views["current"] = {"wrist": views["current"]["wrist"]}
            views["goal"] = {}
        elif damage == "unknown_size":
            import re

            instruction = re.sub(
                r"\b(nut|washer|bolt)\b", r"M42 \1", instruction, count=1
            )
        elif damage == "missing_goal":
            views["goal"] = {}
        elif damage == "one_goal_view":
            views["goal"] = {"wrist": views["goal"]["wrist"]}
        elif damage in ("weak_contradiction", "strong_contradiction"):
            views["goal"] = (
                {
                    k: dict(
                        v,
                        detections=[
                            dict(d, confidence=min(0.38, d["confidence"]))
                            for d in v["detections"]
                        ],
                    )
                    for k, v in views["current"].items()
                }
                if damage == "weak_contradiction"
                else views["current"]
            )
        plan = infer_assignments(instruction, views["current"], views["goal"])
        got = [
            (a.source_class, a.seat_name, a.target_pose, a.support_class) for a in plan
        ]
        correct = (
            got == expected if task.get("ordered") else sorted(got) == sorted(expected)
        )
        rows.append(
            {
                "parent": row["parent_id"],
                "seed": row["seed"],
                "split": row["split"],
                "task": row["task_id"],
                "instruction": row["instruction"],
                "evidence": [a.evidence for a in plan],
                "correct": correct,
                "status": "correct" if correct else "incorrect" if got else "abstain",
                "min_confidence": min((a.confidence for a in plan), default=None),
                "got": got,
                "expected": expected,
            }
        )
    return rows


def scene(name, xyz, confidence=0.95):
    views = {}
    for role, eye in (("left", [-0.35, -0.35, 0.55]), ("right", [0.3, 0.35, 0.50])):
        eye = np.array(eye)
        forward = -eye / np.linalg.norm(eye)
        right = np.cross(forward, [0, 0, 1])
        right /= np.linalg.norm(right)
        rotation = np.stack([right, np.cross(forward, right), forward])
        p = rotation @ (np.asarray(xyz) - eye)
        uv = np.rint(305 * p[:2] / p[2] + [319.5, 179.5]).astype(int)
        mask = np.zeros((360, 640), np.uint8)
        cv2.circle(mask, uv, 5, 1, -1)
        cam = {"rotation": rotation, "translation": -rotation @ eye, "focal": 305.0}
        det = {
            "class_name": name,
            "class_id": CLASSES.index(name),
            "confidence": confidence,
            "mask": mask,
        }
        views[role] = {
            "detections": [det],
            "camera_from_fixture": cam,
            "fixture_keypoints": None,
        }
    return views


class AssignmentTests(unittest.TestCase):
    def setUp(self):
        self.start = scene("nut_m24", (0.25, -0.12, 0.02))
        self.goal = scene("nut_m24", SEATS["hex_m24"])
        self.text = "Seat the nut in the matching pocket."

    def test_registered_frames_and_typed_output(self):
        plan = infer_assignments(self.text, self.start, self.goal)
        self.assertEqual(
            [(a.source_class, a.seat_name, a.order) for a in plan],
            [("nut_m24", "hex_m24", 0)],
        )
        np.testing.assert_allclose(plan[0].source_xyz, (0.25, -0.12, 0.02), atol=0.003)
        self.assertEqual(plan[0].target_xyz, SEATS["hex_m24"])

    def test_disagreement_no_goal_and_static_decoy(self):
        self.assertEqual(
            infer_assignments("Put the nut in the tray", self.start, self.goal), []
        )
        self.assertEqual(infer_assignments(self.text, self.start, {}), [])
        self.assertEqual(infer_assignments(self.text, self.goal, self.goal), [])

    def test_ambiguous_partial_and_low_confidence(self):
        self.assertEqual(
            infer_assignments(
                self.text + " Then put the bolt in the tray.", self.start, self.goal
            ),
            [],
        )
        self.assertEqual(
            infer_assignments(
                self.text, self.start, scene("nut_m24", SEATS["hex_m24"], 0.2)
            ),
            [],
        )
        self.start["left"]["detections"] *= 2
        self.assertEqual(infer_assignments(self.text, self.start, self.goal), [])

    def test_goal_picture_only_and_explicit_size(self):
        plan = infer_assignments(
            "Make the scene match the picture.", self.start, self.goal
        )
        self.assertEqual([a.seat_name for a in plan], ["hex_m24"])
        self.assertEqual(
            infer_assignments("Put the M36 nut in the pocket.", self.start, self.goal),
            [],
        )
        self.assertEqual(
            infer_assignments(
                "Place the nut as shown in the tray.", self.start, self.goal
            ),
            [],
        )

    def test_one_noun_with_two_verbs(self):
        goal = scene("nut_m24", (-0.07, 0.02, 0.017))
        plan = infer_assignments(
            "Pick up the nut and put it in the tray.", self.start, goal
        )
        self.assertEqual([a.seat_name for a in plan], ["tray"])

    def test_nut_over_post_requires_observed_standing_support(self):
        goal = scene("nut_m24", (0.1, -0.2, 0.015))
        self.assertEqual(
            infer_assignments("Put the nut over the post", self.start, goal), []
        )
        support = scene("bolt_m16x50", (0.1, -0.2, 0.035))
        for role, view in goal.items():
            bolt = support[role]["detections"][0]
            top = scene("bolt_m16x50", (0.1, -0.2, 0.054))[role]["detections"][0]
            bolt["mask"] |= top["mask"]
            view["detections"].append(bolt)
            self.start[role]["detections"].append(bolt)
        plan = infer_assignments("Put the nut over the post", self.start, goal)
        self.assertEqual(
            [(a.seat_name, a.support_class) for a in plan],
            [("on:bolt_m16x50", "bolt_m16x50")],
        )

    def test_fallback_needs_live_seat_landmark_and_exact_metric(self):
        from .goal_assignment import TRAY_CORNERS

        for view in self.start.values():
            camera = view["camera_from_fixture"]
            landmarks = np.zeros((14, 3))
            for i, xyz in enumerate([*SEATS.values(), *TRAY_CORNERS], 4):
                ray = camera["rotation"] @ xyz + camera["translation"]
                landmarks[i, :2] = camera["focal"] * ray[:2] / ray[2] + [319.5, 179.5]
                landmarks[i, 2] = 0.96
            view["fixture_keypoints"] = landmarks
        for txt, target in [
            ("Put the M24 nut in its matching hex pocket.", "hex_m24"),
            ("Put the M24 nut in the tray.", "tray"),
        ]:
            plan = infer_assignments(txt, self.start, {})
            self.assertEqual(
                [(a.seat_name, a.evidence) for a in plan], [(target, "instruction")]
            )
            self.assertEqual(infer_assignments(txt, self.start, {}, completed=plan), [])
            self.assertLessEqual(plan[0].confidence, 0.69)
        for txt in [
            "Put the M42 nut in the tray.",
            "Put the nut in the M42 hex pocket.",
            "Put the nut in the leftmost pocket.",
            "Put the nut in the tray over the hole.",
        ]:
            self.assertEqual(infer_assignments(txt, self.start, {}), [])
        for view in self.start.values():
            view["fixture_keypoints"][7, 2] = 0
        self.assertEqual(infer_assignments(self.text, self.start, {}), [])

    def test_nut_fallback_to_observed_compatible_post(self):
        goal = scene("nut_m24", (0.25, -0.12, 0.02))
        support = scene("bolt_m24x70", (0.1, -0.2, 0.042))
        top = scene("bolt_m24x70", (0.1, -0.2, 0.074))
        for role, view in goal.items():
            det = support[role]["detections"][0]
            det["mask"] |= top[role]["detections"][0]["mask"]
            view["detections"].append(det)
        plan = infer_assignments("Put the M24 nut over the M24 post.", goal, {})
        self.assertEqual(
            [(a.seat_name, a.evidence) for a in plan],
            [("on:bolt_m24x70", "instruction")],
        )
        self.assertEqual(
            infer_assignments("Put the M24 nut over the M42 post.", goal, {}), []
        )

    def test_m42_seat_and_wrong_bolt_length_also_veto_goal_images(self):
        for text in [
            "Put the nut into the hex pocket M42.",
            "Put the M42 nut in the pocket.",
        ]:
            self.assertEqual(infer_assignments(text, self.start, self.goal), [])
        b = scene("bolt_m16x50", (0.24, -0.1, 0.02))
        g = scene("bolt_m16x50", SEATS["bore_m16"])
        self.assertEqual(
            infer_assignments("Put the M16x99 bolt in the hole.", b, g), []
        )

    def test_verified_prefix_keeps_only_the_pending_step(self):
        bolt_start = scene("bolt_m16x50", (0.15, -0.14, 0.03))
        bolt_goal = scene("bolt_m16x50", SEATS["bore_m16"])
        for role in self.goal:
            self.start[role]["detections"].extend(bolt_start[role]["detections"])
            self.goal[role]["detections"].extend(bolt_goal[role]["detections"])
        text = "Seat the nut in its matching pocket, then put the bolt into its hole."
        plan = infer_assignments(text, self.start, self.goal)
        self.assertEqual(len(plan), 2)
        for role in self.goal:
            self.start[role]["detections"] = [
                d
                for d in self.start[role]["detections"]
                if d["class_name"] != "nut_m24"
            ]
        remaining = infer_assignments(text, self.start, self.goal, completed=plan[:1])
        self.assertEqual([(a.order, a.seat_name) for a in remaining], [(1, "bore_m16")])

    def test_single_view_registered_is_insufficient(self):
        self.assertFalse(_localize({"left": self.start["left"]}))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--shard", nargs="+", type=Path, required=True)
    p.add_argument("--weights", type=Path)
    p.add_argument(
        "--damage",
        choices=(
            "none",
            "missing_goal",
            "one_goal_view",
            "missing_current",
            "unknown_size",
            "weak_contradiction",
            "strong_contradiction",
        ),
        default="none",
    )
    p.add_argument("--out", type=Path)
    args = p.parse_args()
    model = Perception(args.weights) if args.weights else None
    results = [r for root in args.shard for r in score_shard(root, model, args.damage)]
    summary = {
        "rows": len(results),
        "damage": args.damage,
        "outcomes": dict(Counter(r["status"] for r in results)),
        "mode": "checkpoint" if model else "label-conditioned",
        "model_revision": model.revision if model else None,
    }
    print(json.dumps(summary, sort_keys=True))
    if args.out:
        args.out.write_text(
            json.dumps({"summary": summary, "rows": results}, indent=2) + "\n"
        )
