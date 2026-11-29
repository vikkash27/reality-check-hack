"""Role-labelled goal conditioning for LeRobot ACT."""

import hashlib
import os
from pathlib import Path

import torch
from lerobot.policies.act.modeling_act import ACT, ACTPolicy
from lerobot.policies.pretrained import PreTrainedPolicy
from lerobot.utils.constants import OBS_IMAGES
from torch import nn
from torch.nn.functional import interpolate

from .configuration_goal_act import IMAGE_FEATURES, RESNET_NAME, RESNET_SHA256, GoalACTConfig


class GoalACT(ACT):
    def __init__(self, config: GoalACTConfig) -> None:
        super().__init__(config)
        self.camera_roles = nn.Embedding(len(IMAGE_FEATURES), config.dim_model)
        nn.init.normal_(self.camera_roles.weight, std=0.02)
        self.encoder_img_feat_input_proj.register_forward_hook(self._identify_camera)
        if config.initialize_imagenet_backbone:
            path = Path(os.environ['RC_ACT_BACKBONE']) / RESNET_NAME
            with path.open('rb') as stream:
                if hashlib.file_digest(stream, 'sha256').hexdigest() != RESNET_SHA256:
                    raise ValueError('Bundled ResNet18 checksum differs from ImageNet V1')
            state = torch.load(path, map_location='cpu', weights_only=True)
            for key in ('fc.weight', 'fc.bias'):
                state.pop(key)
            self.backbone.load_state_dict(state, strict=True)

    def _identify_camera(self, _module, _inputs, features):
        role = self.camera_roles.weight[self._camera_index].to(dtype=features.dtype)
        self._camera_index += 1
        return features + role.view(1, -1, 1, 1)

    def forward(self, batch):
        # Vanilla ACT repeats the same 2D positions for every camera. Tag projected
        # tokens so exchanging a current and a goal image changes model input.
        view_keys = tuple(self.config.image_features)
        images = dict(zip(view_keys, batch[OBS_IMAGES], strict=True))
        ordered = [images[key] for key in IMAGE_FEATURES]
        size = (self.config.image_height, self.config.image_width)
        if ordered[0].shape[-2:] != size:
            sizes = [image.shape[0] for image in ordered]
            resized = interpolate(torch.cat(ordered), size=size, mode='bilinear', align_corners=False, antialias=True)
            ordered = resized.split(sizes)
        self._camera_index = 0
        result = super().forward({**batch, OBS_IMAGES: ordered})
        if self._camera_index != len(IMAGE_FEATURES):
            raise RuntimeError('LeRobot ACT camera projection contract changed')
        return result


class GoalACTPolicy(ACTPolicy):
    config_class = GoalACTConfig
    name = 'goal_act'

    def __init__(self, config: GoalACTConfig, **kwargs) -> None:
        PreTrainedPolicy.__init__(self, config)
        config.validate_features()
        self.model = GoalACT(config)
        self.reset()
