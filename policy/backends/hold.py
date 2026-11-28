"""Explicit contract-smoke backend. This is not a learned manipulation policy."""
from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping


class HoldBackend:
    def load(self, weights_dir: Path, config: Mapping[str, Any]) -> None:
        self.chunk_size = config["chunk_size"]

    def reset(self, episode_id: str) -> None:
        pass

    def predict_actions(self, obs: Mapping[str, Any]) -> list[list[float]]:
        opening = obs["proprio"]["gripper"]
        return [[0.0] * 6 + [opening] for _ in range(self.chunk_size)]
