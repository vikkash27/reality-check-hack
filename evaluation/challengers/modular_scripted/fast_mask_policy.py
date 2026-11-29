"""Learned part masks with the optical entrant's RGB fixture registration."""

import json
import os

import numpy as np

from .generic_policy import TrainedGenericPolicy
from .optical_perception import OpticalPerception
from .perception import CLASSES, decode_segment, preprocess, sha


class FastMaskPerception(OpticalPerception):
    def __init__(self, root):
        import onnxruntime as ort

        super().__init__()
        receipt = json.loads((root / "fast_mask.json").read_text())
        model = root / "fast_mask.onnx"
        if (
            receipt.get("schema") != "modular-fast-mask-optical-v1"
            or tuple(receipt["classes"]) != CLASSES
            or sha(model) != receipt["onnx_sha256"]
        ):
            raise ValueError("Invalid fast segmentation artifact or class order")
        self.confidence = float(receipt["confidence"])
        self.iou = float(receipt["iou"])
        if not 0 < self.confidence < 1 or not 0 < self.iou < 1:
            raise ValueError("Invalid segmentation thresholds")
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
        self.session = ort.InferenceSession(str(model), options, providers=providers)
        (image,) = self.session.get_inputs()
        if image.shape != [1, 3, 640, 640] or image.type != "tensor(float)":
            raise ValueError("Expected float32 1x3x640x640 segmentation input")
        self.input_name = image.name

    def warmup(self):
        self.predict(np.zeros((360, 640, 3), dtype=np.uint8), "wrist")

    def predict(self, bgr, role, *, pose=True):
        optical = super().predict(bgr, role, pose=pose)
        raw = self.session.run(None, {self.input_name: preprocess(bgr)})
        return dict(optical, detections=decode_segment(raw, self.confidence, self.iou))


class FastMaskOpticalPolicy(TrainedGenericPolicy):
    def _load_perception(self, weights):
        return FastMaskPerception(weights)
