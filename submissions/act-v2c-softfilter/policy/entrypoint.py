"""LeRobot 0.7.0 ACT policy for Reality Check (UR12e + Robotiq 2F-140), team Dexterous.

Weights come from /weights (RC_WEIGHTS_DIR): a LeRobot ACT checkpoint (config.json, model.safetensors, pre/post
processor files) plus policy_config.json. Inputs: wrist/left/right + goal-wrist JPEGs, 6 joint positions and the
measured gripper. Output: an action_chunk of up to 16 joint_delta actions (6 joint increments + absolute gripper).

Safety wrapper after the network (policy/act_guard.py). Default variant "soft_f": a soft barrier (flange speed passes
unchanged below 0.40 m/s and is tanh-squashed toward 0.57 m/s, the stop is 0.6; increments toward a published box
plane are ramped down inside 10 cm), J1 within HOME +-90 deg, J3 within -160..-30 deg, no gripper-closing slowdown.
Variants "base" (hard 0.5 m/s cap, slower closing) and "te_tight" (temporal ensembling) are kept via RC_ACT_VARIANT.
Optional contact guard: RC_ACT_CG=1. The network predicts a 100-step chunk; the first 16 rows are returned per call.
"""
from __future__ import annotations

import base64
import copy
import io
import json
import os
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image

from rc_sdk.contract import observation_error
from rc_sdk.policy import Policy

from policy import act_guard
from policy.act_guard import HOME_Q, guard_chunk

MAX_EPISODE_REQUESTS = 1200
# Variants. "base": one forward pass per 16 steps, guard 0.5 m/s. "te_tight": temporal ensembling (every
# RC_ACT_QUERY steps), guard 0.45 m/s, 5 cm box margin, slower descents near the table.
VARIANTS = {
    "base": dict(te=False, query=16, cap=0.50, box=0.010, slow_z=None),
    "te_tight": dict(te=True, query=1, cap=0.45, box=0.050, slow_z=0.20),
    # "soft_f" (default): chunk mode, soft flange-speed barrier (act_guard.SOFT), no gripper-closing slowdown.
    "soft_f": dict(te=False, query=16, cap=0.50, box=0.010, slow_z=None, soft=True, close=1.0),
}
DEFAULT_VARIANT = "soft_f"
TE_COEFF = 0.01
CLOSE_MARGIN = 0.02  # gripper command this far below the measured opening counts as closing


def _img(b64: str) -> torch.Tensor:
    with Image.open(io.BytesIO(base64.b64decode(b64))) as im:
        a = np.asarray(im.convert("RGB"), dtype=np.float32) / 255.0
    return torch.from_numpy(np.ascontiguousarray(a.transpose(2, 0, 1)))


class ACTPolicy(Policy):
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.policy = None

    def load(self) -> None:
        self.policy = None
        from lerobot.configs.policies import PreTrainedConfig
        from lerobot.policies.act.modeling_act import ACTPolicy as LeRobotACT
        from lerobot.policies.factory import make_pre_post_processors

        src = Path(os.environ.get("RC_WEIGHTS_DIR") or "/weights")
        if not (src / "config.json").is_file() and (src / "pretrained_model" / "config.json").is_file():
            src = src / "pretrained_model"
        pc_path = src / "policy_config.json"
        pc = json.loads(pc_path.read_text()) if pc_path.is_file() else {}
        self.chunk = int(pc.get("chunk_size", 16))
        if not 1 <= self.chunk <= 16:
            raise ValueError("chunk_size must be 1..16")
        self.slow = float(pc.get("safety", {}).get("closing_slowdown", 0.3))
        name = os.environ.get("RC_ACT_VARIANT", DEFAULT_VARIANT)
        v = dict(VARIANTS[name])
        if "close" in v:
            self.slow = float(v["close"])
        if os.environ.get("RC_ACT_QUERY"):
            v["query"] = int(os.environ["RC_ACT_QUERY"])
        # Optional contact guard (env): below 10 cm TCP height the descent is capped at 0.025 m/s and a joint increment that
        # leaves the commanded target >= 12 mm from the measured pose is clipped. RC_ACT_CG=1 enables it;
        # RC_ACT_CGALL=1 applies the 12 mm lead rule at every height; RC_ACT_CGLEAD (m), RC_ACT_CGZ (m), RC_ACT_CGVZ (m/s).
        act_guard.SOFT = bool(v.get("soft", False))
        act_guard.CG = os.environ.get("RC_ACT_CG") == "1"
        act_guard.CG_ALL = os.environ.get("RC_ACT_CGALL") == "1"
        for env, attr in (("RC_ACT_CGZ", "CG_Z"), ("RC_ACT_CGVZ", "CG_VZ"), ("RC_ACT_CGLEAD", "CG_LEAD")):
            if os.environ.get(env):
                setattr(act_guard, attr, float(os.environ[env]))
        self.variant, self.v = name, v
        act_guard.FLANGE_SPEED_LIMIT = v["cap"]
        act_guard.BOX_MARGIN = v["box"]
        act_guard.SLOW_Z = v["slow_z"]
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        cfg = PreTrainedConfig.from_pretrained(str(src))
        cfg.device = self.device
        cfg.pretrained_backbone_weights = None  # offline: all weights are in model.safetensors
        model = LeRobotACT.from_pretrained(str(src), config=cfg)
        model.eval()
        self.pre, self.post = make_pre_post_processors(
            model.config, pretrained_path=str(src),
            preprocessor_overrides={"device_processor": {"device": self.device}})
        self.image_keys = [k for k in model.config.input_features if k.startswith("observation.images.")]
        model.reset()
        self.policy = model
        self._episode = None
        self._target = HOME_Q.copy()
        self._actions: dict[int, dict[str, Any]] = {}
        self._last_step = -1
        self._fwd: list[float] = []
        self._chunks: list[tuple[int, np.ndarray]] = []
        self._goal_key = None
        self._goal_t = None
        # warm-up so the first judged /act is not slow
        dummy = {k: torch.zeros(3, 360, 640) for k in self.image_keys}
        dummy["observation.state"] = torch.tensor(list(HOME_Q) + [1.0], dtype=torch.float32)
        dummy["task"] = ""
        with torch.inference_mode():
            self.post(self.policy.predict_action_chunk(self.pre(dummy)))
        print(f"[act-sub] loaded {src} device={self.device} cams={self.image_keys} chunk={self.chunk} "
              f"closing_slowdown={self.slow} variant={self.variant} {self.v}", flush=True)

    def _frame(self, obs: dict) -> dict:
        views = {"wrist": obs["images"]["wrist"], "left": obs["images"]["left"], "right": obs["images"]["right"],
                 "goal_wrist": obs["goal"]["wrist"], "goal_left": obs["goal"]["left"], "goal_right": obs["goal"]["right"]}
        frame: dict[str, Any] = {}
        for key in self.image_keys:
            role = key.split(".")[-1]
            if role.startswith("goal"):
                gk = (role, hash(views[role]))
                if self._goal_key != gk:  # the goal view is constant within an episode: decode once
                    self._goal_key, self._goal_t = gk, _img(views[role])
                frame[key] = self._goal_t
            else:
                frame[key] = _img(views[role])
        p = obs["proprio"]
        frame["observation.state"] = torch.tensor(list(p["joint_pos"]) + [float(p["gripper"])], dtype=torch.float32)
        frame["task"] = obs.get("instruction", "")
        return frame

    def act(self, obs: dict[str, Any]) -> dict[str, Any]:
        with self._lock:
            if self.policy is None:
                raise RuntimeError("Policy has not loaded successfully")
            error = observation_error(obs)
            if error:
                raise ValueError(error)
            ep, step = obs["episode_id"], obs["step"]
            if ep != self._episode:
                self._episode, self._actions, self._last_step = ep, {}, -1
                self._chunks = []
                self._target = HOME_Q.copy()
                self.policy.reset()
            if step in self._actions:
                return copy.deepcopy(self._actions[step])
            if step < self._last_step:
                raise ValueError("Uncached out-of-order observation")
            if len(self._actions) >= MAX_EPISODE_REQUESTS:
                raise ValueError("Episode exceeded the 1,200-request control horizon")
            batch = self.pre(self._frame(obs))
            t0 = time.perf_counter()
            with torch.inference_mode():
                chunk = self.policy.predict_action_chunk(batch)
                raw = self.post(chunk).detach().float().cpu().numpy().reshape(-1, chunk.shape[-1])
            if self.device == "cuda":
                torch.cuda.synchronize()
            self._fwd.append((time.perf_counter() - t0) * 1000)
            raw = np.nan_to_num(raw[:16].astype(np.float64))
            raw[:, :6] = np.clip(raw[:, :6], -0.05, 0.05)
            raw[:, 6] = np.clip(raw[:, 6], 0.0, 1.0)
            n_out = max(1, min(self.v["query"], self.chunk, 16))
            if self.v["te"]:
                self._chunks.append((step, raw))
                self._chunks = [c for c in self._chunks if step + n_out - 1 - c[0] < len(c[1])][-16:]
                rows = np.zeros((n_out, 7))
                for j in range(n_out):
                    s_j = step + j
                    use = [c for c in self._chunks if 0 <= s_j - c[0] < len(c[1])]
                    w = np.exp(-TE_COEFF * np.arange(len(use)))  # oldest chunk weighs most (ACT convention)
                    rows[j, :6] = sum(wi * c[1][s_j - c[0], :6] for wi, c in zip(w, use)) / w.sum()
                    rows[j, 6] = use[-1][1][s_j - use[-1][0], 6]  # gripper stays out of the ensemble
            else:
                rows = raw[: self.chunk]
            measured = float(obs["proprio"]["gripper"])
            closing = rows[:, 6] < measured - CLOSE_MARGIN
            rows[closing, :6] *= self.slow
            act_guard.CG_MEAS = np.asarray(obs["proprio"]["joint_pos"], dtype=np.float64)
            rows, self._target = guard_chunk(rows, self._target)
            acts = [{"type": "joint_delta", "values": [float(v) for v in r[:6]], "gripper": float(r[6])} for r in rows]
            out = acts[0] if len(acts) == 1 else {"type": "action_chunk", "actions": acts, "chunk_len": len(acts)}
            self._actions[step] = copy.deepcopy(out)
            self._last_step = step
            if len(self._fwd) % 50 == 1:
                print(f"[act-sub] fwd_ms p50={np.median(self._fwd):.1f} max={max(self._fwd):.1f} n={len(self._fwd)}",
                      flush=True)
            return out
