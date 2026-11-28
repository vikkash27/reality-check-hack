"""Shared interface owned jointly by the learning and runtime workstreams.

The backend returns already-denormalised event commands. Every row is six
increments of the COMMANDED joint target, followed by an absolute gripper
opening (0 closed, 1 open). It must not return absolute joint positions.

The supplied real dataset stores absolute joint targets. The data/learning
owners must validate its conversion before training this command interface.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping, Protocol


class ActionBackend(Protocol):
    def load(self, weights_dir: Path, config: Mapping[str, Any]) -> None:
        """Load all model assets by local path; never fetch missing assets."""
        ...

    def reset(self, episode_id: str) -> None:
        """Clear temporal history when a new episode is observed."""
        ...

    def predict_actions(self, obs: Mapping[str, Any]) -> list[list[float]]:
        """Return 1..16 rows of seven finite event command values.

        Convert tensors/arrays to ordinary Python lists in the backend.
        The wrapper caches duplicates, including repeated warmup requests; a
        fresh episode ID resets this backend. Warm up additional model shapes
        in load() if needed rather than advancing state on duplicate requests.
        Return legal commands: wrapper clipping is logged but is not a substitute
        for a verified absolute-target-to-increment conversion.
        """
        ...
