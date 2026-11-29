"""Optical provider regressions and optional held-out RGB reset evaluation."""

import argparse
import base64
import json
import unittest
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np

from .goal_assignment import _localize, infer_assignments
from .optical_perception import ROLES, OpticalPerception, _point, _register_left


def wire(bgr):
    options = [
        cv2.IMWRITE_JPEG_QUALITY,
        90,
        cv2.IMWRITE_JPEG_SAMPLING_FACTOR,
        cv2.IMWRITE_JPEG_SAMPLING_FACTOR_444,
    ]
    return base64.b64encode(cv2.imencode(".jpg", bgr, options)[1]).decode()


class OpticalTests(unittest.TestCase):
    def test_unregistered_and_unseen_frames_abstain(self):
        provider = OpticalPerception()
        provider.warmup()
        blank = np.zeros((360, 640, 3), np.uint8)
        wires = {r: wire(blank) for r in ROLES}
        provider.set_observation({"images": wires, "goal": wires})
        for image in [blank, 255 - blank]:
            for role in ROLES:
                row = provider.predict(image, role)
                self.assertEqual(row["detections"], [])
                self.assertIsNone(row["camera_from_fixture"])
                self.assertIsNone(row["fixture_keypoints"])
        with self.assertRaises(ValueError):
            provider.predict(blank, "other")

    def test_left_camera_needs_a_visible_fixture(self):
        blank = np.full((360, 640, 3), 180, np.uint8)
        self.assertIsNone(_register_left(blank, np.array([0.55, -0.20]), 0))

    def test_ambiguous_parallel_rays_abstain(self):
        ray = (np.zeros(3), np.array([0, 0, 1.0]))
        self.assertIsNone(_point(ray, ray))


def check_resets(root):
    provider = OpticalPerception()
    provider.warmup()
    for manifest in sorted(root.glob("*/records.json")):
        task = json.loads((manifest.parent / "task.json").read_text())
        for sample in json.loads(manifest.read_text()):
            obs = {"images": {}, "goal": {}}
            for frame in sample["frames"]:
                kind = "images" if frame["role"] == "current" else "goal"
                obs[kind][frame["view"]] = wire(
                    cv2.imread(str(manifest.parent / frame["image"]))
                )
            started = perf_counter()
            provider.set_observation(obs)
            views = {}
            for kind, wires in obs.items():
                views[kind] = {
                    r: provider.predict(
                        cv2.imdecode(
                            np.frombuffer(base64.b64decode(wires[r]), np.uint8),
                            cv2.IMREAD_COLOR,
                        ),
                        r,
                    )
                    for r in ROLES
                }
            plan = infer_assignments(
                sample["instruction"], views["images"], views["goal"]
            )
            elapsed = perf_counter() - started
            # Instance annotations and the authored task enter only the scorer.
            part_names = {p["id"]: p["part"] for p in task["parts"]}
            expected = [
                (part_names[g["part"]], g.get("seat") or "on:" + part_names[g["on"]])
                for g in task["goals"]
            ]
            observed = [(a.source_class, a.seat_name) for a in plan]
            matches = (
                observed == expected
                if task["ordered"]
                else sorted(observed) == sorted(expected)
            )
            detections = []
            for frame in sample["frames"]:
                view = views["images" if frame["role"] == "current" else "goal"][
                    frame["view"]
                ]
                instances = cv2.imread(
                    str(manifest.parent / frame["instance_mask"]), cv2.IMREAD_UNCHANGED
                )
                for d in view["detections"]:
                    mask = d["mask"]
                    iou = max(
                        (
                            np.count_nonzero(mask & (instances == o["instance_id"]))
                            / max(
                                1,
                                np.count_nonzero(
                                    mask | (instances == o["instance_id"])
                                ),
                            )
                            for o in frame["objects"]
                            if o["class_name"] == d["class_name"]
                        ),
                        default=0,
                    )
                    detections.append(
                        [frame["role"], frame["view"], d["class_name"], round(iou, 3)]
                    )
            yield {
                "task": sample["task_id"],
                "seed": sample["seed"],
                "split": sample["split"],
                "registered": provider.base is not None,
                "current": list(_localize(views["images"])),
                "expected": expected,
                "plan": observed,
                "status": "correct" if matches else "wrong" if plan else "abstain",
                "mask_iou": detections,
                "seconds": round(elapsed, 4),
            }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--held-out", type=Path, required=True)
    for result in check_resets(parser.parse_args().held_out):
        print(json.dumps(result), flush=True)
