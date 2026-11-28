"""Direct motor policy conditioned on its own estimated target-minus-jaw vector."""
from pathlib import Path

import numpy as np
import torch
from torch import nn

from ...model import tokenize
from ..model import SpatialPolicy


class GroundedPolicy(SpatialPolicy):
    def __init__(self):
        super().__init__()
        self.offset_head = nn.Sequential(nn.Linear(256, 96), nn.SiLU(), nn.Linear(96, 3))
        self.offset_logits = nn.Linear(3, 42, bias=False)
        # The initial motor rows match the comparison policy exactly. Each link can learn immediately.
        nn.init.zeros_(self.offset_logits.weight)
        # A fixed unit change (10 cm per normalized unit) applies to labels and predictions.
        self.offset_unit_m = 0.1

    def actions_with_offset(self, fused, xyz_m):
        adjustment = self.offset_logits(xyz_m / self.offset_unit_m).float().reshape(-1, 6, 7)
        joint_logits = self.joints(fused).float().reshape(-1, 6, 6)
        aperture_logits = self.gripper(fused).float().reshape(-1, 6, 1)
        return torch.cat([
            .05 * (joint_logits + adjustment[:, :, :6]).tanh(),
            (aperture_logits + adjustment[:, :, 6:]).sigmoid(),
        ], dim=-1)

    def actions_and_offset(self, *inputs):
        fused = self.encode(*inputs)
        predicted_m = self.offset_head(fused).float() * self.offset_unit_m
        return self.actions_with_offset(fused, predicted_m), predicted_m

    def forward(self, *inputs):
        return self.actions_and_offset(*inputs)[0]

    @torch.inference_mode()
    def inspect_offsets(self, images, instruction, state, alternatives=None):
        """Offline diagnostics. Encode an observation once and optionally intervene on the estimate."""
        images = np.asarray(images)
        state = np.asarray(state, dtype=np.float32)
        if images.shape != (6, 54, 96, 3) or images.dtype != np.uint8:
            raise ValueError("Expected current and goal RGB in wrist, left, right order")
        if state.shape != (7,) or not np.isfinite(state).all():
            raise ValueError("Expected seven finite measured values")
        device = self.grid.device
        views = torch.tensor(images, device=device)
        inputs = (views[None, :3], views[None, 3:], torch.tensor([tokenize(instruction)], device=device),
                  torch.tensor(state[None], device=device))
        fused = self.encode(*inputs)
        predicted = self.offset_head(fused).float() * self.offset_unit_m
        def commands(offset):
            return self.actions_with_offset(fused, offset)[0].cpu().numpy()
        interventions = {}
        for name, xyz in (alternatives or {}).items():
            value = torch.as_tensor(xyz, device=device, dtype=torch.float32)
            if value.shape != (3,) or not value.isfinite().all():
                raise ValueError("Intervention must be a finite world-frame vector in metres")
            interventions[name] = commands(value[None])
        return predicted[0].cpu().numpy(), commands(predicted), interventions

    def predict_offset(self, images, instruction, state):
        return self.inspect_offsets(images, instruction, state)[0]


def load_policy(path, device="cpu"):
    value = torch.load(Path(path), map_location="cpu", weights_only=True)
    if value["format"] != "pure-requested-part-v1":
        raise ValueError("Unexpected grounded policy format")
    model = GroundedPolicy()
    model.load_state_dict(value["model"])
    return model.to(device).eval()
