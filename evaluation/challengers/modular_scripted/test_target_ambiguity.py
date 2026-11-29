"""Instruction-relevant ambiguity, through normal prediction and goal planning."""

import base64
import copy
import io
import unittest
from contextlib import redirect_stdout
from unittest.mock import patch

import cv2
import numpy as np

from . import generic_policy as controller
from .goal_assignment import SEATS, TRAY_CORNERS, _localize, infer_assignments
from .test_goal_assignment import scene


def merge(*views):
    result = copy.deepcopy(views[0])
    for more in views[1:]:
        for role in result:
            result[role]["detections"].extend(copy.deepcopy(more[role]["detections"]))
    for view in result.values():
        camera = view["camera_from_fixture"]
        camera.update(inliers=14, reprojection_rmse_px=0.0)
        points = np.zeros((14, 3))
        for index, xyz in enumerate([*SEATS.values(), *TRAY_CORNERS], 4):
            ray = camera["rotation"] @ xyz + camera["translation"]
            points[index, :2] = camera["focal"] * ray[:2] / ray[2] + [319.5, 179.5]
            points[index, 2] = 0.99
        view["fixture_keypoints"] = points
    # The wrist entry is a third prediction role, not an extra triangulation ray.
    result["wrist"] = {
        "detections": [],
        "camera_from_fixture": None,
        "fixture_keypoints": None,
    }
    return result


def clutter(views):
    result = copy.deepcopy(views)
    for name in (
        "nut_m12",
        "nut_m16",
        "nut_m20",
        "washer_m12",
        "washer_m16",
        "washer_m20",
    ):
        extra = scene(name, (0.2, 0.08, 0.005), confidence=0.999)
        for role in ("left", "right"):
            for index in range(2):
                det = copy.deepcopy(extra[role]["detections"][0])
                det["mask"] = np.roll(det["mask"], 20 * index, axis=1)
                det["is_distractor"] = True
                result[role]["detections"].append(det)
    return result


class TargetAmbiguityTests(unittest.TestCase):
    text = "Insert the smaller bolt into its matching hole, then seat the nut in its matching hex pocket."

    def setUp(self):
        self.current = merge(
            scene("bolt_m16x50", (0.2, -0.1, 0.02)),
            scene("bolt_m30x100", (0.18, -0.2, 0.03)),
            scene("nut_m30", (0.24, -0.12, 0.02)),
        )
        self.goal = merge(
            scene("bolt_m16x50", SEATS["bore_m16"]),
            scene("bolt_m30x100", (0.18, -0.2, 0.03)),
            scene("nut_m30", SEATS["hex_m30"]),
        )

    def names(self, current=None, goal=None, text=None):
        return [
            (a.source_class, a.seat_name)
            for a in infer_assignments(
                text or self.text,
                current if current is not None else self.current,
                goal if goal is not None else self.goal,
            )
        ]

    def test_duplicate_high_confidence_distractors_preserve_fixture_plan(self):
        self.assertEqual(
            self.names(clutter(self.current), clutter(self.goal)),
            [("bolt_m16x50", "bore_m16"), ("nut_m30", "hex_m30")],
        )

    def test_duplicate_target_abstains(self):
        for name in ("bolt_m16x50", "nut_m30"):
            for side in ("current", "goal"):
                with self.subTest(name=name, side=side):
                    current, goal = clutter(self.current), clutter(self.goal)
                    target = current if side == "current" else goal
                    det = next(
                        d
                        for d in target["left"]["detections"]
                        if d["class_name"] == name
                    )
                    target["left"]["detections"].append(copy.deepcopy(det))
                    self.assertEqual(self.names(current, goal), [])

    def test_small_nut_clutter_does_not_block_visible_matching_pocket_fallback(self):
        goal = copy.deepcopy(self.goal)
        for view in goal.values():
            view["detections"] = [
                d for d in view["detections"] if d["class_name"] != "nut_m30"
            ]
        self.assertEqual(
            self.names(clutter(self.current), clutter(goal)),
            [("bolt_m16x50", "bore_m16"), ("nut_m30", "hex_m30")],
        )

    def test_requested_washer_and_explicit_small_nut_remain_eligible(self):
        for name, text in [
            ("washer_m33", "Place the washer in the tray."),
            ("nut_m12", "Place the M12 nut in the tray."),
        ]:
            with self.subTest(name=name):
                current = merge(scene(name, (0.23, -0.11, 0.005)))
                goal = merge(scene(name, (-0.0735, 0, 0.006)))
                if name == "washer_m33":
                    current, goal = clutter(current), clutter(goal)
                else:
                    for view in current.values():
                        for det in view["detections"]:
                            det["is_distractor"] = True
                self.assertEqual(self.names(current, goal, text), [(name, "tray")])
                target = next(
                    d for d in current["left"]["detections"] if d["class_name"] == name
                )
                current["left"]["detections"].append(copy.deepcopy(target))
                self.assertEqual(self.names(current, goal, text), [])

    def test_duplicate_live_support_abstains_without_poisoning_other_classes(self):
        source = scene("washer_m33", (0.24, -0.12, 0.003))
        destination = scene("washer_m33", (0.1, -0.2, 0.015))
        support = scene("bolt_m30x100", (0.1, -0.2, 0.064))
        tip = scene("bolt_m30x100", (0.1, -0.2, 0.104))
        for role in support:
            support[role]["detections"][0]["mask"] |= tip[role]["detections"][0]["mask"]
        current, goal = merge(source, support), merge(destination, support)
        text = "Put the M33 washer over the M30 bolt."
        self.assertEqual(
            self.names(clutter(current), clutter(goal), text),
            [("washer_m33", "on:bolt_m30x100")],
        )
        duplicate = next(
            d for d in goal["left"]["detections"] if d["class_name"] == "bolt_m30x100"
        )
        goal["left"]["detections"].append(copy.deepcopy(duplicate))
        self.assertEqual(self.names(current, goal, text), [])

    def test_prediction_controller_retains_clutter_and_independent_watchdog(self):
        current, goal = clutter(self.current), clutter(self.goal)
        predictions = []

        class Predictor:
            def predict(self, image, role):
                predictions.append(role)
                return copy.deepcopy((goal if image.mean() > 20 else current)[role])

        class Skill:
            stage = "test_dispatch"
            failed = done = False
            reason = "test_dispatch"

            def __init__(self, assignment, *_):
                self.assignment = assignment

            def act(self, *_args, **_kwargs):
                return controller.hold(1.0, 4)

            def sync_command(self, _target):
                pass

        def jpeg(value):
            _, encoded = cv2.imencode(".jpg", np.full((360, 640, 3), value, np.uint8))
            return base64.b64encode(encoded).decode()

        obs = {
            "episode_id": "ambiguous-distractor-test",
            "step": 0,
            "instruction": self.text,
            "images": dict.fromkeys(controller.ROLES, jpeg(0)),
            "goal": dict.fromkeys(controller.ROLES, jpeg(80)),
            "proprio": {"gripper": 1.0},
        }
        policy = controller.TrainedGenericPolicy()
        policy.episode = None
        policy.perception = Predictor()
        transform = (np.eye(3), np.array([0.0, 0.0, controller.TABLE_Z]))
        with (
            patch.object(controller, "fixture_to_base", return_value=transform),
            patch.object(controller, "GenericSkill", Skill),
            redirect_stdout(io.StringIO()),
        ):
            policy.act(obs)
            self.assertIsNotNone(policy.active, policy.diagnostics())
            self.assertEqual(policy.active.source_class, "bolt_m16x50")
            self.assertEqual(len(policy.plan), 2)
            self.assertIsNone(policy.stopped)
            self.assertEqual(len(predictions), 6)
            self.assertEqual(len(policy.current["left"]["detections"]), 15)
            self.assertNotIn("nut_m12", _localize(policy.current))
            self.assertEqual(policy.reason, "test_dispatch")
            obs["step"] = controller.STEP_LIMIT
            response = policy.act(obs)
        self.assertEqual(policy.stopped, "episode_watchdog")
        self.assertTrue(all(not any(a["values"]) for a in response["actions"]))
