"""Competition entry point. Model work belongs in policy/backends/.

The judged runtime handles HTTP, readiness and identifier echoes. This class
loads an explicit local configuration and returns only the action object.
"""
from __future__ import annotations

import copy
import json
import os
import threading
from pathlib import Path
from typing import Any

from rc_sdk.contract import observation_error
from rc_sdk.policy import Policy

from policy.actions import format_actions
from policy.backends.base import ActionBackend
from policy.backends.flux import FluxBackend
from policy.backends.hold import HoldBackend

MAX_EPISODE_REQUESTS = 1200


class TeamPolicy(Policy):
    def __init__(self) -> None:
        self._backend: ActionBackend | None = None
        self._lock = threading.Lock()
        self._episode_id: str | None = None
        self._actions: dict[int, dict[str, Any]] = {}
        self._last_step = -1
        self._clipped_requests = 0
        self._clipped_values = [0] * 7

    def load(self) -> None:
        # Failed reloads must not leave an old backend ready for accidental use.
        self._backend = None
        self._episode_id = None
        self._actions.clear()
        self._last_step = -1
        self._clipped_requests = 0
        self._clipped_values = [0] * 7
        weights_dir = Path(os.environ.get("RC_WEIGHTS_DIR") or "/weights")
        config_path = weights_dir / "policy_config.json"
        if not config_path.is_file():
            raise FileNotFoundError(f"Required local configuration is missing: {config_path}")
        config = json.loads(config_path.read_text(encoding="utf-8"))
        if not isinstance(config, dict):
            raise ValueError("policy_config.json must contain an object")
        if type(config.get("config_version")) is not int or config["config_version"] != 1:
            raise ValueError("policy_config.json requires config_version=1")
        chunk_size = config.get("chunk_size")
        if type(chunk_size) is not int or not 1 <= chunk_size <= 16:
            raise ValueError("chunk_size must be an integer from 1 to 16")
        backend_name = config.get("backend")
        if backend_name == "hold":
            backend: ActionBackend = HoldBackend()
        elif backend_name == "flux":
            if config.get("runtime") == "ur12e_projection":
                from policy.backends.flux_projection import FluxProjectionBackend

                backend = FluxProjectionBackend()
            else:
                backend = FluxBackend()
        elif backend_name == "cosmos_edge":
            from policy.backends.cosmos_edge import CosmosEdgeBackend

            backend = CosmosEdgeBackend()
        else:
            raise ValueError("backend must explicitly be 'hold', 'flux', or 'cosmos_edge'")
        backend.load(weights_dir, config)
        self._chunk_size = chunk_size
        self._backend = backend
        if backend_name == "hold":
            print("[team-policy] HOLD CONTRACT SMOKE ONLY: no trained model or manipulation capability", flush=True)
        elif backend_name == "cosmos_edge":
            print("[team-policy] Cosmos3-Edge backend loaded from local model snapshot", flush=True)
        else:
            print("[team-policy] FLUX backend loaded from local model snapshot", flush=True)

    def act(self, obs: dict[str, Any]) -> dict[str, Any]:
        with self._lock:
            if self._backend is None:
                raise RuntimeError("Policy has not loaded successfully")
            # The HTTP runtime validates this too. Reuse the same check for
            # direct development/evaluation callers instead of a weaker subset.
            error = observation_error(obs)
            if error:
                raise ValueError(error)
            episode_id, step = obs["episode_id"], obs["step"]
            if episode_id != self._episode_id:
                self._backend.reset(episode_id)
                self._episode_id = episode_id
                self._actions.clear()
                self._last_step = -1
                self._clipped_requests = 0
                self._clipped_values = [0] * 7
            if step in self._actions:
                return copy.deepcopy(self._actions[step])
            if step < self._last_step:
                raise ValueError("Uncached out-of-order observation; temporal history cannot be reconstructed")
            if len(self._actions) >= MAX_EPISODE_REQUESTS:
                raise ValueError("Episode exceeded the 1,200-request control horizon")
            rows = self._backend.predict_actions(obs)
            clipped_channels = []
            action = format_actions(
                rows, max_actions=self._chunk_size,
                on_clip=lambda row, channel, old, new: clipped_channels.append(channel),
            )
            if clipped_channels:
                self._clipped_requests += 1
                for channel in clipped_channels:
                    self._clipped_values[channel] += 1
                # Log cumulative diagnostics on requests 1, 2, 4, 8, ... that
                # clip, rather than flooding the judged run's bounded log.
                if self._clipped_requests & (self._clipped_requests - 1) == 0:
                    print("[team-policy] " + json.dumps({
                        "event": "command_clipping", "episode_id": episode_id, "step": step,
                        "clipped_requests": self._clipped_requests,
                        "joint_values_clipped": self._clipped_values[:6],
                        "gripper_values_clipped": self._clipped_values[6],
                    }), flush=True)
            self._actions[step] = copy.deepcopy(action)
            self._last_step = step
            return action
