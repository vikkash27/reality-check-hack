"""Offline standalone learned-policy entry point for organiser SDK serving."""
import json
import os
from pathlib import Path
from hashlib import sha256

from rc_sdk.policy import Policy
from .model import LearnedPolicy


class LearnedMotorPolicy(Policy):
    def load(self):
        root=Path(os.environ.get("RC_WEIGHTS_DIR","/weights"))
        config=json.loads((root/"model_config.json").read_text())
        if config["format"]!="reality-check-conditional-joint-primitive-v1":
            raise ValueError("Unknown learned motion format")
        for name,digest in config["files"].items():
            if sha256((root/name).read_bytes()).hexdigest()!=digest:
                raise ValueError(f"Learned checkpoint checksum mismatch: {name}")
        self.policy=LearnedPolicy(root)

    def act(self,observation):
        return self.policy.act(observation)

    def diagnostics(self):
        return self.policy.diagnostics()
