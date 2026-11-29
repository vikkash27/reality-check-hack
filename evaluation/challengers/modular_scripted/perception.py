"""Strict offline YOLO ONNX inference and fixture-local camera registration.

No engine, scene state, task ID or seed is imported. Inputs are contestant RGB.
The model manifest explicitly identifies every artifact and confidence threshold.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import cv2
import numpy as np

from .quality import verify_weight_validation

CLASSES = (
    "bolt_m16x50",
    "bolt_m24x70",
    "bolt_m30x100",
    "nut_m12",
    "nut_m16",
    "nut_m20",
    "nut_m24",
    "nut_m30",
    "nut_m36",
    "washer_m12",
    "washer_m16",
    "washer_m20",
    "washer_m33",
    "fixture",
)

KEYPOINT_NAMES = (
    "block_top_0",
    "block_top_1",
    "block_top_2",
    "block_top_3",
    "bore_m16",
    "bore_m24",
    "bore_m30",
    "hex_m24",
    "hex_m30",
    "hex_m36",
    "tray_inner_0",
    "tray_inner_1",
    "tray_inner_2",
    "tray_inner_3",
)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def preprocess(bgr):
    if bgr.shape != (360, 640, 3) or bgr.dtype != np.uint8:
        raise ValueError("Expected unmodified640x360uint8BGR input")
    square = cv2.copyMakeBorder(
        bgr, 140, 140, 0, 0, cv2.BORDER_CONSTANT, value=(114, 114, 114)
    )
    return (
        np.ascontiguousarray(
            square[:, :, ::-1].transpose(2, 0, 1)[None], dtype=np.float32
        )
        / 255
    )


def rows(prediction, features):
    value = np.asarray(prediction)
    if value.ndim != 3 or value.shape[0] != 1:
        raise ValueError("Expected single-batch rawYOLO output")
    value = value[0]
    if value.shape[0] == features:
        value = value.T
    if value.ndim != 2 or value.shape[1] != features or not np.isfinite(value).all():
        raise ValueError("Unexpected rawYOLO feature shape or nonfinite output")
    return value


def nms(candidates, confidence, iou):
    kept = []
    for class_id in sorted({r["class_id"] for r in candidates}):
        subset = [r for r in candidates if r["class_id"] == class_id]
        boxes = [
            (
                float(r["box"][0]),
                float(r["box"][1]),
                float(r["box"][2] - r["box"][0]),
                float(r["box"][3] - r["box"][1]),
            )
            for r in subset
        ]
        indices = cv2.dnn.NMSBoxes(
            boxes, [r["confidence"] for r in subset], confidence, iou
        )
        for index in np.asarray(indices, dtype=int).reshape(-1):
            kept.append(subset[index])
    return sorted(kept, key=lambda r: -r["confidence"])


def decode_segment(outputs, confidence=0.35, iou=0.5, *, input_size=640):
    if len(outputs) != 2:
        raise ValueError("SegmentONNX must expose prediction and prototypes")
    prototype = np.asarray(outputs[1])
    if (
        prototype.ndim != 4
        or prototype.shape[0] != 1
        or not np.isfinite(prototype).all()
    ):
        raise ValueError("Expected mask prototypes batch1")
    channels = prototype.shape[1]
    predictions = rows(outputs[0], 4 + len(CLASSES) + channels)
    class_scores = predictions[:, 4 : 4 + len(CLASSES)]
    class_ids = class_scores.argmax(axis=1)
    scores = class_scores[np.arange(len(predictions)), class_ids]
    candidates = []
    for index in np.flatnonzero(scores >= confidence):
        row = predictions[index]
        class_id = int(class_ids[index])
        score = float(scores[index])
        x, y, w, h = map(float, row[:4])
        box = np.array([x - w / 2, y - h / 2, x + w / 2, y + h / 2])
        box *= 640 / input_size
        candidates.append(
            {
                "index": index,
                "class_id": class_id,
                "confidence": score,
                "box": box,
                "coefficients": row[-channels:],
            }
        )
    result = []
    for candidate in nms(candidates, confidence, iou):
        logits = np.einsum(
            "c,cp->p", candidate["coefficients"], prototype[0].reshape(channels, -1)
        )
        logits = logits.reshape(prototype.shape[2:])
        mask = cv2.resize(logits, (640, 640), interpolation=cv2.INTER_LINEAR) > 0
        box = candidate["box"]
        x0, y0 = np.floor(np.clip(box[:2], 0, 640)).astype(int)
        x1, y1 = np.ceil(np.clip(box[2:], 0, 640)).astype(int)
        cropped = np.zeros((640, 640), dtype=bool)
        cropped[y0:y1, x0:x1] = mask[y0:y1, x0:x1]
        box = box - np.array([0, 140, 0, 140])
        box[[0, 2]] = np.clip(box[[0, 2]], 0, 640)
        box[[1, 3]] = np.clip(box[[1, 3]], 0, 360)
        result.append(
            {
                "class_name": CLASSES[candidate["class_id"]],
                "class_id": candidate["class_id"],
                "confidence": candidate["confidence"],
                "box_xyxy": box,
                "mask": cropped[140:500],
            }
        )
    return result


def decode_pose(outputs, confidence=0.35, iou=0.5):
    if len(outputs) != 1:
        raise ValueError("PoseONNX must expose one rawprediction tensor")
    predictions = rows(outputs[0], 4 + 1 + 14 * 3)
    candidates = []
    for row in predictions[predictions[:, 4] >= confidence]:
        x, y, w, h = map(float, row[:4])
        candidates.append(
            {
                "class_id": 0,
                "confidence": float(row[4]),
                "box": np.array([x - w / 2, y - h / 2, x + w / 2, y + h / 2]),
                "keypoints": row[5:].reshape(14, 3).copy(),
            }
        )
    kept = nms(candidates, confidence, iou)
    if not kept:
        return None
    keypoints = kept[0]["keypoints"]
    keypoints[:, 1] -= 140
    return keypoints


def intrinsics(focal):
    return np.array([[focal, 0, 319.5], [0, focal, 179.5], [0, 0, 1]], dtype=float)


def register_fixture(keypoints, anchors, focal, minimum_confidence=0.35):
    if keypoints is None:
        return None
    keypoints = np.asarray(keypoints, dtype=float)
    anchors = np.asarray(anchors, dtype=float)
    if keypoints.shape != (14, 3) or anchors.shape != (14, 3):
        raise ValueError("Expected14ordered fixture anchors/keypoints")
    usable = (
        (keypoints[:, 2] >= minimum_confidence)
        & (keypoints[:, 0] >= 0)
        & (keypoints[:, 0] < 640)
        & (keypoints[:, 1] >= 0)
        & (keypoints[:, 1] < 360)
    )
    if usable.sum() < 6:
        return None
    success, rvec, tvec, inliers = cv2.solvePnPRansac(
        anchors[usable],
        keypoints[usable, :2],
        intrinsics(focal),
        None,
        iterationsCount=100,
        reprojectionError=4.0,
        confidence=0.999,
        flags=cv2.SOLVEPNP_EPNP,
    )
    if not success or inliers is None or len(inliers) < 6:
        return None
    chosen = inliers[:, 0]
    rvec, tvec = cv2.solvePnPRefineLM(
        anchors[usable][chosen],
        keypoints[usable, :2][chosen],
        intrinsics(focal),
        None,
        rvec,
        tvec,
    )
    predicted, _ = cv2.projectPoints(
        anchors[usable][chosen], rvec, tvec, intrinsics(focal), None
    )
    error = float(
        np.sqrt(
            np.mean(
                np.sum((predicted[:, 0] - keypoints[usable, :2][chosen]) ** 2, axis=1)
            )
        )
    )
    rotation = cv2.Rodrigues(rvec)[0]
    translation = tvec[:, 0]
    if (
        error > 3.0
        or not np.isfinite(translation).all()
        or np.any((anchors @ rotation.T + translation)[:, 2] <= 0)
    ):
        return None
    return {
        "rotation": rotation,
        "translation": translation,
        "reprojection_rmse_px": error,
        "inliers": len(chosen),
        "focal": float(focal),
    }


def pixel_to_fixture(uv, camera, height):
    """Intersect a pixel ray with a known fixture-local height, not a scene pose."""
    rotation = np.asarray(camera["rotation"])
    translation = np.asarray(camera["translation"])
    uv = np.asarray(uv, dtype=float)
    eye = -rotation.T @ translation
    ray = np.r_[(uv - [319.5, 179.5]) / camera["focal"], 1.0] @ rotation
    if abs(ray[2]) < 1e-8:
        return None
    distance = (height - eye[2]) / ray[2]
    return eye + distance * ray if distance > 0 else None


class Perception:
    def __init__(self, weights, *, require_production=False, session_factory=None):
        root = Path(weights).resolve()
        manifest = json.loads((root / "modular_perception.json").read_text())
        if (
            manifest.get("schema") != "modular-perception-onnx-v1"
            or tuple(manifest["classes"]) != CLASSES
        ):
            raise ValueError("Unsupported modelmanifest or changedclassorder")
        if tuple(manifest["keypoint_names"]) != KEYPOINT_NAMES:
            raise ValueError("Expected14ordered keypointnames")
        if require_production and manifest.get("production_eligible") is not True:
            raise ValueError(
                "Trained entrant requires production-certified model exports"
            )
        if require_production:
            verify_weight_validation(root, manifest)
        self.anchors = np.asarray(manifest["fixture_anchors_m"], dtype=float)
        if self.anchors.shape != (14, 3) or not np.isfinite(self.anchors).all():
            raise ValueError("Invalid canonical fixture anchors")
        self.names = tuple(manifest["keypoint_names"])
        self.manifest = manifest
        self.sessions = {}
        if session_factory is None:
            import onnxruntime as ort

            available = ort.get_available_providers()
            providers = [
                p
                for p in ("CUDAExecutionProvider", "CPUExecutionProvider")
                if p in available
            ]
            options = ort.SessionOptions()
            options.intra_op_num_threads = (
                min(4, len(os.sched_getaffinity(0)))
                if hasattr(os, "sched_getaffinity")
                else 4
            )
            options.inter_op_num_threads = 1

            def session_factory(path):
                return ort.InferenceSession(str(path), options, providers=providers)

        for kind in ("segment", "pose"):
            item = manifest[kind]
            path = (root / item["file"]).resolve()
            if (
                not path.is_relative_to(root)
                or not path.is_file()
                or sha(path) != item["sha256"]
            ):
                raise ValueError("Missing or changed offline" + kind + "artifact")
            self.sessions[kind] = session_factory(path)
        self.confidence = float(manifest.get("confidence", 0.35))
        self.iou = float(manifest.get("iou", 0.5))
        if not 0 < self.confidence < 1 or not 0 < self.iou < 1:
            raise ValueError("Invalid detector confidence or overlap threshold")
        self.revision = sha(root / "modular_perception.json")

    def warmup(self):
        """Check declared input/output contract and initialize both sessions."""
        for session in self.sessions.values():
            (model_input,) = session.get_inputs()
            if (
                model_input.shape != [1, 3, 640, 640]
                or model_input.type != "tensor(float)"
            ):
                raise ValueError("Expected static FP32 1x3x640x640 ONNX input")
        self.predict(np.zeros((360, 640, 3), dtype=np.uint8), "wrist")

    def predict(self, bgr, role, *, pose=True):
        if role not in ("wrist", "left", "right"):
            raise ValueError("Unknown camera role")
        tensor = preprocess(bgr)
        session = self.sessions["segment"]
        detections = decode_segment(
            session.run(None, {session.get_inputs()[0].name: tensor}),
            self.confidence,
            self.iou,
        )
        keypoints = camera = None
        if pose:
            session = self.sessions["pose"]
            keypoints = decode_pose(
                session.run(None, {session.get_inputs()[0].name: tensor}),
                self.confidence,
                self.iou,
            )
            focal = 180 / np.tan(np.deg2rad((61.1 if role == "wrist" else 54.9) / 2))
            camera = register_fixture(keypoints, self.anchors, focal, self.confidence)
        return {
            "detections": detections,
            "fixture_keypoints": keypoints,
            "camera_from_fixture": camera,
        }
