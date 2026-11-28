"""Evaluation adapter for the frozen washer endpoint actor, without changing its actions."""

from hashlib import sha256
import importlib.util
import os
from pathlib import Path
import sys

import numpy as np


IDENTITY = "692de02a936d66b5b6a1f00bee25c60c9b221ed87d97c9064df1e0440c0f96bb"
SOURCES = {
    "actor.py": "bd7af30cbfd4a37c76faa642859bd19ba93a22bdc8833da6967ead9200513a9c",
    "vision.py": "fc2a58484568a08a1c05ef3c5fc3c4a858c4fe80a9ec0f4c10583676355f3544",
}
WEIGHTS = {
    "config.json": "b84a0f005b8dc1712a6cc5b44c93ed621d31bbd2528c7738fadd4a9e73afd41c",
    "model.npz": "d430b8fa594170dfb19e4a18110bc684815f7a264d69ea84aaa4c1d1c0b1dfbb",
}


def validate_pins(source: Path, weights: Path) -> dict:
    for root, pins in ((source, SOURCES), (weights, WEIGHTS)):
        for name, expected in pins.items():
            path = root / name
            observed = sha256(path.read_bytes()).hexdigest()
            if observed != expected:
                raise ValueError(f"Frozen actor hash mismatch for {path}: {observed}")
    return {
        "identity": IDENTITY,
        "git_sha": None,  # The source files were uncommitted at freeze time.
        "source_sha256": SOURCES["actor.py"],
        "source_files": SOURCES.copy(),
        "weights_sha256": WEIGHTS["model.npz"],
        "weight_files": WEIGHTS.copy(),
        "entry": "actor:LearnedActor",
        "control_path": "At reset the image encoder processes all three current/goal "
        "pairs. Only wrist landmarks enter the endpoint regressor. On each call a "
        "learned classifier uses instruction, measured state and controller history "
        "to select a learned endpoint head. A deterministic slew limiter converts "
        "the selected six joint positions into six identical delta rows. The "
        "selected aperture is clipped to [0,1] and repeated across all six rows.",
    }


def _load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def make_observed_policy(source: Path, weights: Path):
    """Load only the pinned code, and expose its most recent verified call as last_trace."""
    validate_pins(source, weights)
    # actor.py imports its sibling as a top-level module named 'vision'.
    previous_vision = sys.modules.get("vision")
    sys.modules["vision"] = _load_module("_washer_trace_vision", source / "vision.py")
    try:
        actor = _load_module("_washer_trace_actor", source / "actor.py").LearnedActor
    finally:
        if previous_vision is None:
            del sys.modules["vision"]
        else:
            sys.modules["vision"] = previous_vision

    class ObservedActor(actor):
        def load(self):
            # The real actor reads this directory only while loading the verified weights.
            previous = os.environ.get("RC_WEIGHTS_DIR")
            os.environ["RC_WEIGHTS_DIR"] = str(weights.resolve())
            try:
                super().load()
            finally:
                if previous is None:
                    os.environ.pop("RC_WEIGHTS_DIR", None)
                else:
                    os.environ["RC_WEIGHTS_DIR"] = previous
            self.last_trace = None

        def act(self, obs):
            key = obs["episode_id"], obs["step"]
            if self.last == key:
                packet = super().act(obs)
                self.last_trace = {
                    **self.last_trace,
                    "image_features_updated": False,
                    "cached": True,
                }
                return packet
            reset = self.episode != key[0] or key[1] == 0
            command = np.array(obs["proprio"]["joint_pos"] if reset else self.command)
            head = {}

            def profile(frame, event, _arg):
                if event == "return" and frame.f_code is actor.act.__code__:
                    local = frame.f_locals
                    if "desired" in local:
                        head["endpoint"] = local["desired"].copy()
                        head["mode"] = int(local["mode"])

            previous = sys.getprofile()
            sys.setprofile(profile)
            try:
                packet = super().act(obs)
            finally:
                sys.setprofile(previous)
            endpoint = head["endpoint"]
            if endpoint.shape != (7,) or not np.isfinite(endpoint).all():
                raise ValueError("Expected seven finite raw endpoint values")
            diff = endpoint[:6] - command
            delta = diff / max(6.0, np.abs(diff).max() / 0.028)
            aperture = np.clip(endpoint[6], 0.0, 1.0)
            decoded = np.tile(np.r_[delta, aperture], (6, 1))
            wire = [[*row["values"], row["gripper"]] for row in packet["actions"]]
            np.testing.assert_array_equal(wire, decoded)
            self.last_trace = {
                "raw_head": endpoint.tolist(),
                "command_before": command.tolist(),
                "selected_head": head["mode"],
                "decoded_model": decoded.tolist(),
                "wire_rows": wire,
                "image_features_updated": reset,
                "cached": False,
            }
            return packet

    return ObservedActor()
