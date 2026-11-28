"""Trace the event participant's Torch 6x7 direct head using evaluation-only forward hooks."""

import hashlib
import importlib
import json
import re
import sys
from pathlib import Path
from types import ModuleType

import numpy as np

SOURCES = {
    "training/pure_vla/model.py": "639560b9d642771848c41385d3e6aecc2ce49b6721d8bcb753bdfe98ba9e52aa",
    "training/pure_vla/participant.py": "d9f31f79786f68ad53f789506c3197d206664eb1c11494ff4fb39d04dc5ed5c3",
}
ENTRY = "training.pure_vla.participant:PurePolicy"


def file_sha(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def validate_pins(source, weights, expected_sha):
    if not isinstance(expected_sha, str) or not re.fullmatch(
        r"[0-9a-f]{64}", expected_sha
    ):
        raise ValueError("Supply the full expected lowercase SHA256 of model.pt")
    checkpoint = weights / "model.pt"
    actual = file_sha(checkpoint)
    if actual != expected_sha:
        raise ValueError(
            f"model.pt digest mismatch: expected {expected_sha}, read {actual}"
        )
    for filename, sha in SOURCES.items():
        if file_sha(source / filename) != sha:
            raise ValueError(
                f"Participant source differs from the tested direct architecture: {filename}"
            )
    manifest = json.loads((source / "manifest.json").read_text())
    if manifest != {"contract": "v0", "schema_version": 3, "entry_point": ENTRY}:
        raise ValueError("Expected the staged pure VLA participant manifest")
    import torch

    return {
        "participant_entry": ENTRY,
        "source_files_sha256": SOURCES,
        "source_reference_git": "7ff45c01094fdf011d14bdec28902aea3cd83433",
        "weights_sha256": actual,
        "checkpoint_file": "model.pt",
        "model_format": "pure-vla-1",
        "raw_head_shape": [6, 7],
        "torch_version": torch.__version__,
        "device": "cuda" if torch.cuda.is_available() else "cpu",
    }


def make_observed_policy(source, weights, expected_sha):
    # Validate before importing the participant or deserializing a checkpoint.
    validate_pins(source, weights, expected_sha)
    # SDK stage is a PEP 420 package. The checkout also has a regular "training"
    # package, so give this verified copy a private parent for its relative import.
    package_name = "_rc_paired_torch_source"
    package = ModuleType(package_name)
    package.__path__ = [str((source / "training/pure_vla").resolve())]
    sys.modules[package_name] = package
    participant = importlib.import_module(package_name + ".participant")
    model_module = importlib.import_module(package_name + ".model")
    for module, relative in [
        (participant, "training/pure_vla/participant.py"),
        (model_module, "training/pure_vla/model.py"),
    ]:
        if Path(module.__file__).resolve() != (source / relative).resolve():
            raise RuntimeError(f"A different {relative} was imported")
    import torch

    class ObservedPolicy(participant.PurePolicy):
        def load(self):
            torch.set_num_threads(2)
            super().load()
            if file_sha(weights / "model.pt") != expected_sha:
                raise ValueError("Checkpoint changed during participant load")
            self.model.head.register_forward_hook(self.record_head)
            self.model.register_forward_hook(self.record_decoded)

        def record_head(self, _module, _input, out):
            self._head = out.detach().reshape(6, 7).clone()

        def record_decoded(self, _module, _input, out):
            self._decoded = out.detach().reshape(6, 7).clone()

        def act(self, obs):
            self._head = self._decoded = None
            packet = super().act(obs)
            if self._head is None or self._decoded is None:
                raise RuntimeError("Participant did not execute the expected head")
            raw = self._head
            recomputed = torch.cat(
                (raw[:, :6].tanh() * 0.05, raw[:, 6:].sigmoid()), dim=-1
            )
            torch.testing.assert_close(recomputed, self._decoded, rtol=0, atol=0)
            wire_rows = [
                [*action["values"], action["gripper"]] for action in packet["actions"]
            ]
            decoded = self._decoded.cpu().numpy()
            np.testing.assert_array_equal(decoded, wire_rows)
            self.last_trace = {
                "raw_head": raw.cpu().tolist(),
                "decoded_model": decoded.tolist(),
                "wire_rows": wire_rows,
            }
            return packet

    return ObservedPolicy()
