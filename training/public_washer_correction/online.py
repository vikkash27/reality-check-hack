"""Participant class for an offline bundle with a frozen ridge head, calibration and native VAE."""

import os
from pathlib import Path

from transfer_dispatch.policy import TransferDispatchPolicy

from .controller import install
from .head import digest, load_picker


class LearnedWasherPolicy(TransferDispatchPolicy):
    def load(self):
        import json

        from native import Encoder

        root = Path(os.environ.get("RC_WEIGHTS_DIR", "/weights"))
        if (
            digest(root / "calibration.npz")
            != json.loads((root / "frozen.json").read_text())["calibration_sha256"]
        ):
            raise ValueError("calibration digest mismatch")
        super().load()
        self.encoder = Encoder(root)
        pick, self.head_info = load_picker(root, "flux", self.embedding)
        install(self, pick)

    def embedding(self, sample):
        return self.encoder.batch([sample["jpeg"]])[0]
