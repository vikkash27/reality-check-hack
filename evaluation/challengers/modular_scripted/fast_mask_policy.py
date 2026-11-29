"""Learned part masks with the optical entrant's RGB fixture registration."""

import json
import os

import cv2
import numpy as np

from .generic_policy import TrainedGenericPolicy
from .optical_perception import OpticalPerception
from .perception import CLASSES, decode_segment, preprocess, sha


class FastMaskPerception(OpticalPerception):
    def __init__(self, root):
        import onnxruntime as ort

        super().__init__()
        receipt = json.loads((root / "fast_mask.json").read_text())
        if tuple(receipt["classes"]) != CLASSES:
            raise ValueError("Invalid segmentation class order")
        if receipt["schema"] == "modular-fast-mask-optical-v1":
            models = {"fast": dict(receipt, file="fast_mask.onnx", imgsz=640)}
            self.routes = dict.fromkeys(CLASSES, "fast")
        elif receipt["schema"] == "modular-class-routed-masks-v2":
            models, self.routes = receipt["models"], receipt["routes"]
        else:
            raise ValueError("Unknown segmentation artifact")
        if set(self.routes) != set(CLASSES) or set(self.routes.values()) != set(models):
            raise ValueError("Incomplete segmentation routing")
        options = ort.SessionOptions()
        options.intra_op_num_threads = (
            min(4, len(os.sched_getaffinity(0)))
            if hasattr(os, "sched_getaffinity")
            else 4
        )
        options.inter_op_num_threads = 1
        providers = [
            p
            for p in ("CUDAExecutionProvider", "CPUExecutionProvider")
            if p in ort.get_available_providers()
        ]
        self.heads = {}
        for name, item in models.items():
            file = item["file"]
            if file != f"{name}_mask.onnx" or "/" in name or "\\" in name:
                raise ValueError("Invalid segmentation model path")
            model = root / file
            if sha(model) != item["onnx_sha256"]:
                raise ValueError("Segmentation model digest mismatch")
            size = item["imgsz"]
            confidence, iou = item["confidence"], item["iou"]
            if size not in (640, 960) or not 0 < confidence < 1 or not 0 < iou < 1:
                raise ValueError("Invalid segmentation input or thresholds")
            session = ort.InferenceSession(str(model), options, providers=providers)
            (image,) = session.get_inputs()
            if image.shape != [1, 3, size, size] or image.type != "tensor(float)":
                raise ValueError("Segmentation input disagrees with frozen manifest")
            self.heads[name] = (session, image.name, size, confidence, iou)

    def warmup(self):
        self.predict(np.zeros((360, 640, 3), dtype=np.uint8), "wrist")

    def predict(self, bgr, role, *, pose=True):
        optical = super().predict(bgr, role, pose=pose)
        inputs, detections = {}, []
        for name, (session, input_name, size, confidence, iou) in self.heads.items():
            if size not in inputs:
                if size == 640:
                    inputs[size] = preprocess(bgr)
                else:
                    scaled = cv2.resize(bgr, (960, 540), interpolation=cv2.INTER_LINEAR)
                    square = cv2.copyMakeBorder(
                        scaled,
                        210,
                        210,
                        0,
                        0,
                        cv2.BORDER_CONSTANT,
                        value=(114, 114, 114),
                    )
                    inputs[size] = (
                        np.ascontiguousarray(
                            square[:, :, ::-1].transpose(2, 0, 1)[None],
                            dtype=np.float32,
                        )
                        / 255
                    )
            raw = session.run(None, {input_name: inputs[size]})
            predictions = decode_segment(raw, confidence, iou, input_size=size)
            detections.extend(
                d for d in predictions if self.routes[d["class_name"]] == name
            )
        detections.sort(key=lambda d: -d["confidence"])
        return dict(optical, detections=detections)


class FastMaskOpticalPolicy(TrainedGenericPolicy):
    def _load_perception(self, weights):
        return FastMaskPerception(weights)
