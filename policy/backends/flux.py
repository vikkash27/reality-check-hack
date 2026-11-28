"""Implementation seam for the learning owner; FLUX is not integrated yet.

Implement ActionBackend here using the verified BFL API and mounted model
assets. Preserve the seven-channel event-command boundary. Missing weights or
an unsupported setup must fail loading; never fall back to the smoke backend.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping


class FluxBackend:
    def load(self, weights_dir: Path, config: Mapping[str, Any]) -> None:
        raise NotImplementedError(
            "FLUX backend is not implemented. Learning owner: add local-path "
            "model loading, six-view preprocessing and verified UR12e command "
            "decoding in policy/backends/flux.py. No fallback was selected."
        )

    def reset(self, episode_id: str) -> None:
        raise NotImplementedError("FLUX episode reset is not implemented")

    def predict_actions(self, obs: Mapping[str, Any]) -> list[list[float]]:
        raise NotImplementedError("FLUX inference is not implemented")
