"""RGB-only challenger entry point for an isolated stock-controller export."""

import json
import os
from pathlib import Path

from transfer_dispatch.policy import TransferDispatchPolicy

from .controller import install
from .head import digest, load_picker


class RGBReleasePolicy(TransferDispatchPolicy):
    def load(self):
        root = Path(os.environ.get("RC_WEIGHTS_DIR", "/weights"))
        record = json.loads((root / "frozen.json").read_text())
        if digest(root / "calibration.npz") != record["calibration_sha256"]:
            raise ValueError("calibration mismatch")
        super().load()
        choose, self.head_info = load_picker(root, "rgb_only")
        install(self, choose)
