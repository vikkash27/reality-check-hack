"""Offline Reality Check Policy for the G2 ACT challenger."""

from __future__ import annotations

import base64
import copy
from io import BytesIO
import json
import os
from pathlib import Path
import threading
from typing import Any

from rc_sdk.contract import observation_error
from rc_sdk.policy import Policy

from policy.actions import format_actions
from policy.backends.flux import HOME_Q, clamp_event_step

# Upper bounds on the distance of each joint axis to both task speed points,
# from the official UR12e link lengths and a 0.30 m wrist-to-palm allowance.
# A step below 0.073 m by this triangle-inequality bound avoids server scaling.
SPEED_LEVER_ARMS = (1.76, 1.76, 1.14, .54, .42, .30)
SPEED_STEP_M = .073


def absolute_to_wire(start_target, absolute):
    target = list(start_target)
    rows = []
    for row in absolute:
        delta = clamp_event_step([float(value) - before for value, before in zip(row[:6], target)], target)
        travel_bound = sum(abs(step) * arm for step, arm in zip(delta, SPEED_LEVER_ARMS))
        if travel_bound > SPEED_STEP_M:
            ratio = SPEED_STEP_M / travel_bound
            delta = [step * ratio for step in delta]
        target = [before + step for before, step in zip(target, delta)]
        rows.append([*delta, float(row[6])])
    return format_actions(rows)


class GoalACTSnapshot:
    def __init__(self, root: Path, *, device: str) -> None:
        import torch
        from lerobot.policies.factory import make_pre_post_processors
        from lerobot.processor.pipeline import PolicyProcessorPipeline

        from .configuration_goal_act import ACTION_SEMANTICS, SERVE_STEPS, GoalACTConfig
        from .modeling_goal_act import GoalACTPolicy

        manifest = json.loads((root / 'act_manifest.json').read_text())
        if (manifest.get('schema_version'), manifest.get('action_semantics'), manifest.get('serve_steps')) != (
                'rc-goal-act-v1', ACTION_SEMANTICS, SERVE_STEPS):
            raise ValueError('Invalid local G2 ACT snapshot or action convention')
        model_dir = root / 'policy'
        for name in ('config.json', 'model.safetensors', 'policy_preprocessor.json', 'policy_postprocessor.json'):
            if not (model_dir / name).is_file():
                raise FileNotFoundError(f'Required local ACT asset {name} is missing')
        local_config = json.loads((model_dir / 'config.json').read_text())
        if local_config.get('initialize_imagenet_backbone') is not False:
            raise ValueError('Inference must use the fitted backbone inside model.safetensors')
        cfg = GoalACTConfig.from_pretrained(model_dir, local_files_only=True, device=device)
        self.model = GoalACTPolicy.from_pretrained(model_dir, config=cfg, local_files_only=True, strict=True)
        self.preprocessor, self.postprocessor = make_pre_post_processors(
            policy_cfg=cfg, pretrained_path=model_dir,
            preprocessor_overrides={'device_processor': {'device': device}},
        )
        if not isinstance(self.preprocessor, PolicyProcessorPipeline):
            raise TypeError('ACT preprocessor did not load its training statistics')
        self.model.eval()
        self.torch = torch
        self.device = device

    def predict(self, raw):
        from .configuration_goal_act import PREDICTION_STEPS

        with self.torch.inference_mode():
            batch = self.preprocessor(raw)
            result = self.postprocessor(self.model.predict_action_chunk(batch))
        if result.ndim != 3 or tuple(result.shape[1:]) != (PREDICTION_STEPS, 7):
            raise ValueError(f'Model returned an invalid ACT action shape {result.shape}')
        if not bool(self.torch.isfinite(result).all()):
            raise ValueError('Model returned a nonfinite action')
        return result.cpu()


class GoalACTEntrant(Policy):
    """Manifest entry point: policy.backends.goal_act_runtime:GoalACTEntrant."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._snapshot: GoalACTSnapshot | None = None
        self._episode = None
        self._cache: dict[int, dict[str, Any]] = {}
        self._target = list(HOME_Q)
        self._last_step = 0
        self._previous_rows = []

    def load(self) -> None:
        import torch

        with self._lock:
            self._snapshot = None
            self._episode = None
            self._cache.clear()
            weights = Path(os.environ.get('RC_WEIGHTS_DIR') or '/weights')
            self._snapshot = GoalACTSnapshot(weights, device='cuda' if torch.cuda.is_available() else 'cpu')

    def act(self, obs):
        import numpy as np
        from PIL import Image

        from .configuration_goal_act import CAMERAS, SERVE_STEPS

        with self._lock:
            if self._snapshot is None:
                raise RuntimeError('G2 ACT model is not loaded')
            if error := observation_error(obs):
                raise ValueError(error)
            episode, step = obs['episode_id'], obs['step']
            new_episode = episode != self._episode
            if new_episode and step != 0:
                raise ValueError('Cannot reconstruct absolute command history without a step-0 observation')
            if not new_episode and step in self._cache:
                return copy.deepcopy(self._cache[step])
            if not new_episode and step < self._last_step:
                raise ValueError('Uncached out-of-order observation')
            target = list(HOME_Q) if new_episode else self._target.copy()
            if not new_episode:
                for row in self._previous_rows[:step - self._last_step]:
                    target = [before + delta for before, delta in zip(target, row['values'])]
            torch = self._snapshot.torch
            proprio = obs['proprio']
            raw = {'observation.state': torch.tensor([*proprio['joint_pos'], proprio['gripper']], dtype=torch.float32)}
            for obs_key, prefix in (('images', ''), ('goal', 'goal_')):
                for camera in CAMERAS:
                    with Image.open(BytesIO(base64.b64decode(obs[obs_key][camera], validate=True))) as image:
                        rgb = np.asarray(image.convert('RGB')).copy()
                    raw[f'observation.images.{prefix}{camera}'] = torch.from_numpy(rgb).permute(2, 0, 1).float() / 255
            absolute = self._snapshot.predict(raw)[0, :min(SERVE_STEPS, 1200 - step)].tolist()
            action = absolute_to_wire(target, absolute)
            if new_episode:
                self._cache.clear()
            self._episode, self._last_step, self._target = episode, step, target
            self._previous_rows = action['actions'] if action['type'] == 'action_chunk' else [action]
            self._cache[step] = copy.deepcopy(action)
            return action
