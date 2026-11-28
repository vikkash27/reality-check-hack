import os
from pathlib import Path
import torch
from ..spatial.participant import SpatialParticipant
from .model import load_policy


class SmolParticipant(SpatialParticipant):
    def load(self):
        self.model=load_policy(Path(os.environ.get("RC_WEIGHTS_DIR","/weights")),
                               "cuda" if torch.cuda.is_available() else "cpu")
