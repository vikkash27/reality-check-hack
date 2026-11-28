"""Judged adapter. Public observations enter only the normal, predicted-offset path."""
import os
from pathlib import Path
import torch
from ..participant import SpatialParticipant
from .model import load_policy


class GroundedParticipant(SpatialParticipant):
    def load(self):
        snapshot = Path(os.environ.get("RC_WEIGHTS_DIR", "/weights")) / "model.pt"
        self.model = load_policy(snapshot, "cuda" if torch.cuda.is_available() else "cpu")
