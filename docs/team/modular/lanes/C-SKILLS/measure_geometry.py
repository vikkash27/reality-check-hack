"""Offline geometry uncertainty on persisted render labels; never imported by policy."""

from __future__ import annotations

import argparse
import itertools
import json
from collections import defaultdict
from hashlib import sha256
from pathlib import Path

import cv2
import numpy as np
from evaluation.challengers.modular_scripted.generic_skills import (
    BOLTS,
    CENTER_PIXEL,
    FLAT_PARTS,
    Camera,
    _bolt_points,
    _bolt_pose,
    _bolt_silhouette_center,
)
from evaluation.challengers.modular_scripted.perception import (
    Perception,
)
from evaluation.challengers.modular_scripted.servo import mask_center

SAME_POSITION_M = 0.00005
SAME_ROTATION = 0.0001
ROLE_ORDER = ("left", "right", "wrist")


def describe(values):
    if len(values) == 0:
        return {"n": 0}
    values = np.asarray(values)
    return {
        "n": len(values),
        "median": float(np.median(values)),
        "p90": float(np.percentile(values, 90)),
        "p95": float(np.percentile(values, 95)),
        "max": float(values.max()),
        "over_1": int(np.sum(values > 1.0)),
        "over_6": int(np.sum(values > 6.0)),
    }


def room_camera(frame):
    cal = frame["camera"]
    return Camera(
        np.asarray(cal["camera_position_world"]),
        np.asarray(cal["world_to_camera_R"]).T,
        cal["K"][0][0],
    )


def triangulate(observations):
    """Same centre-ray solve and conditioning gate as the runtime verifier."""
    origins = np.array([camera.eye for camera, *_ in observations])
    rays = []
    for camera, uv, *_ in observations:
        direction = camera.axes @ np.r_[(uv - CENTER_PIXEL) / camera.focal, 1.0]
        rays.append(direction / np.linalg.norm(direction))
    rays = np.asarray(rays)
    normals = np.eye(3) - rays[:, :, None] * rays[:, None, :]
    normal = normals.sum(0)
    if np.linalg.eigvalsh(normal)[0] < 0.065:
        return None
    estimate = np.linalg.solve(normal, (normals @ origins[..., None]).sum(0).ravel())
    residual = (normals @ (estimate - origins)[..., None]).squeeze(-1)
    return estimate, float(np.linalg.norm(residual, axis=1).max())


def match_detection(prediction, obj, label):
    candidates = []
    for det in prediction.get("detections", ()):
        if obj["class_name"] != det["class_name"]:
            continue
        intersection = int(np.sum(det["mask"] & label))
        if intersection:
            iou = intersection / np.sum(det["mask"] | label)
            candidates.append((iou, det))
    return (
        max(candidates, key=lambda row: row[0])[1]
        if candidates and max(row[0] for row in candidates) >= 0.30
        else None
    )


def same_pose(first, second):
    return (
        np.linalg.norm(np.asarray(first["world_position"]) - second["world_position"])
        < SAME_POSITION_M
        and np.linalg.norm(
            np.asarray(first["world_rotation"]) - second["world_rotation"]
        )
        < SAME_ROTATION
    )


def run(shards, limit=None, perception=None):
    stats = defaultdict(list)
    counts = defaultdict(int)
    source = []
    parents = set()
    sample_rows = []
    for shard in shards:
        records_path = shard / "records.json"
        source.append(
            {
                "name": shard.name,
                "records_sha256": sha256(records_path.read_bytes()).hexdigest(),
            }
        )
        for parent in json.loads(records_path.read_text()):
            if parent["parent_id"] in parents or (limit and len(parents) >= limit):
                continue
            parents.add(parent["parent_id"])
            counts["parents"] += 1
            positions = defaultdict(dict)
            paired = defaultdict(dict)
            for frame in parent["frames"]:
                counts["frames"] += 1
                role = frame["view"]
                phase = frame["role"]
                camera = room_camera(frame)
                pixels = cv2.imread(
                    str(shard / frame["instance_mask"]), cv2.IMREAD_UNCHANGED
                )
                if pixels is None:
                    raise ValueError(frame["instance_mask"])
                prediction = None
                if perception:
                    rgb = cv2.imread(str(shard / frame["image"]))
                    prediction = perception.predict(rgb, role)
                if role == "wrist":
                    points = np.asarray(frame["keypoints"]["world_m"])
                    keypoint_pixels = np.asarray(frame["keypoints"]["xy"])
                    for index in range(4, 14):
                        if frame["keypoints"]["visibility"][index] != 2:
                            continue
                        quantized = camera.unproject(
                            np.round(keypoint_pixels[index]), points[index, 2]
                        )
                        if quantized is not None:
                            stats[
                                "wrist_keypoint_integer_quantization_error_mm"
                            ].append(np.linalg.norm(quantized - points[index]) * 1000)
                        if (
                            prediction
                            and prediction.get("fixture_keypoints") is not None
                        ):
                            observed = prediction["fixture_keypoints"][index]
                            if observed[2] >= 0.4:
                                estimate = camera.unproject(
                                    observed[:2], points[index, 2]
                                )
                                if estimate is not None:
                                    stats[
                                        "wrist_onnx_keypoint_error_mm_exact_camera"
                                    ].append(
                                        np.linalg.norm(estimate - points[index]) * 1000
                                    )
                for obj in frame["objects"]:
                    cls = obj["class_name"]
                    if cls == "fixture" or obj["visible_pixels"] < 20:
                        continue
                    family = cls.split("_", 1)[0]
                    counts[f"{family}_visible_frames"] += 1
                    label = pixels == obj["instance_id"]
                    det = {"mask": label, "confidence": 1.0}
                    if prediction is not None:
                        det = match_detection(prediction, obj, label)
                        if det is None:
                            counts[f"{family}_prediction_unmatched"] += 1
                            continue
                    uv = mask_center(det)
                    if uv is None:
                        continue
                    truth = np.asarray(obj["world_position"])
                    axis = np.asarray(obj["world_rotation"])[:, 0]
                    if cls in BOLTS:
                        points = camera.pixels(
                            _bolt_points(BOLTS[cls], [axis])[0] + truth
                        )
                        expected_uv = (points.min(0) + points.max(0)) / 2
                        target_z = truth[2]
                    else:
                        expected_uv = camera.pixels(truth)
                        target_z = truth[2] + FLAT_PARTS[cls][0] / 2
                    point = camera.unproject(uv, target_z)
                    expected = camera.unproject(expected_uv, target_z)
                    if point is None or expected is None:
                        continue
                    offset = (point - expected)[:2]
                    if cls in BOLTS and role == "wrist":
                        silhouette_center = _bolt_silhouette_center(
                            camera, BOLTS[cls], truth, axis
                        )
                        silhouette_point = camera.unproject(silhouette_center, target_z)
                        if silhouette_point is not None:
                            stats[
                                "bolt_single_wrist_silhouette_model_residual_mm"
                            ].append(
                                1000 * np.linalg.norm((point - silhouette_point)[:2])
                            )
                    stats[f"{family}_single_{role}_model_residual_mm"].append(
                        1000 * np.linalg.norm(offset)
                    )
                    if role == "wrist":
                        depth = (truth - camera.eye) @ camera.axes[:, 2]
                        stats["wrist_depth_mm"].append(depth * 1000)
                        one_pixel = [
                            camera.unproject(uv + xy, target_z) for xy in np.eye(2)
                        ]
                        if all(p is not None for p in one_pixel):
                            derivative = (np.asarray(one_pixel) - point)[:, :2]
                            scales = np.linalg.svd(derivative, compute_uv=False)
                            stats["wrist_mm_per_px_least_sensitive_direction"].append(
                                1000 * scales[0]
                            )
                    positions[(phase, obj["instance_id"])][role] = (
                        camera,
                        uv,
                        det,
                        obj,
                        offset,
                    )
                    paired[(role, obj["instance_id"])][phase] = (point, obj)
            for (role, _), samples in paired.items():
                if len(samples) != 2:
                    continue
                first, first_obj = samples["current"]
                second, second_obj = samples["goal"]
                if same_pose(first_obj, second_obj):
                    family = first_obj["class_name"].split("_", 1)[0]
                    stats[f"{family}_stable_same_{role}_false_slip_mm"].append(
                        float(np.linalg.norm((first - second)[:2]) * 1000)
                    )
            for (phase, inst), observation in positions.items():
                ordered = [observation[r] for r in ROLE_ORDER if r in observation]
                if len(ordered) < 2:
                    continue
                obj = ordered[0][3]
                cls = obj["class_name"]
                family = cls.split("_", 1)[0]
                truth = np.asarray(obj["world_position"])
                axis = np.asarray(obj["world_rotation"])[:, 0]
                counts[f"{family}_multiview_instances"] += 1
                per_role = {}
                for first, second in itertools.combinations(observation, 2):
                    first_offset = observation[first][4]
                    second_offset = observation[second][4]
                    disagreements = float(
                        np.linalg.norm(first_offset - second_offset) * 1000
                    )
                    stats[f"{family}_simultaneous_role_disagreement_mm"].append(
                        disagreements
                    )
                    per_role[f"{first}-{second}"] = disagreements
                estimates = []
                for pair in itertools.combinations(ordered, 2):
                    traced = triangulate(pair)
                    if traced is not None and traced[1] <= 0.013:
                        estimates.append(traced[0])
                for first, second in itertools.combinations(estimates, 2):
                    stats[f"{family}_triangulation_switch_false_slip_mm"].append(
                        np.linalg.norm((first - second)[:2]) * 1000
                    )
                traced = triangulate(ordered)
                if traced is None:
                    continue
                estimate, residual = traced
                stats[f"{family}_triangulated_xy_error_mm"].append(
                    np.linalg.norm((estimate - truth)[:2]) * 1000
                )
                stats[f"{family}_triangulated_vertical_error_mm"].append(
                    abs(estimate[2] - truth[2]) * 1000
                )
                if family == "bolt":
                    # Runtime lives in robot-base coordinates; convert exact
                    # world annotations once in the offline measurement.
                    shift = np.array([0.0, 0.0, -0.187])
                    posed = [
                        (Camera(cam.eye + shift, cam.axes, cam.focal), uv, det)
                        for cam, uv, det, *_ in ordered
                    ]
                    candidate = _bolt_pose(cls, estimate + shift, posed)
                    if candidate is not None:
                        direction = float(np.clip(candidate.axis @ axis, -1.0, 1.0))
                        angle = np.degrees(np.arccos(direction))
                        stats["bolt_axis_angle_error_deg"].append(angle)
                        stats[f"bolt_{phase}_axis_angle_error_deg"].append(angle)
                        counts[f"bolt_{phase}_right_head_sign"] += int(direction > 0)
                        stats["bolt_fit_xy_error_mm"].append(
                            np.linalg.norm((candidate.center - truth)[:2]) * 1000
                        )
                    else:
                        counts["bolt_pose_fit_abstained"] += 1
                sample_rows.append(
                    {
                        "parent_id": parent["parent_id"],
                        "phase": phase,
                        "instance": inst,
                        "class": cls,
                        "views": list(observation),
                        "reprojection_error_mm": residual * 1000,
                        "role_disagreement_mm": per_role,
                    }
                )
    return {
        "schema": "generic-role-uncertainty-v1",
        "measurement": "onnx_with_exact_offline_camera"
        if perception
        else "exact_render_raster_masks_and_camera",
        "shards": source,
        "counts": dict(sorted(counts.items())),
        "statistics": {key: describe(values) for key, values in sorted(stats.items())},
        "sample_rows": sample_rows,
    }


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("shards", type=Path, nargs="+")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--weights", type=Path)
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    perception = Perception(args.weights) if args.weights else None
    result = run(args.shards, args.limit, perception)
    result["weights_manifest_sha256"] = (
        sha256((args.weights / "modular_perception.json").read_bytes()).hexdigest()
        if args.weights
        else None
    )
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
