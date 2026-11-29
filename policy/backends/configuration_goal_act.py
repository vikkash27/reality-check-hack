"""LeRobot policy registration for the six-view Reality Check ACT variant."""

from dataclasses import dataclass

from lerobot.configs import PreTrainedConfig
from lerobot.policies.act.configuration_act import ACTConfig

CAMERAS = ('wrist', 'left', 'right')
IMAGE_FEATURES = tuple(
    f'observation.images.{prefix}{camera}'
    for prefix in ('', 'goal_')
    for camera in CAMERAS
)
PREDICTION_STEPS = 32
SERVE_STEPS = 16
RESNET_NAME = 'resnet18-f37072fd.pth'
RESNET_SHA256 = 'f37072fd47e89c5e827621c5baffa7500819f7896bbacec160b1a16c560e07ec'
ACTION_SEMANTICS = 'post_action_absolute_commanded_joint_targets_rad_and_absolute_gripper'


@PreTrainedConfig.register_subclass('goal_act')
@dataclass
class GoalACTConfig(ACTConfig):
    chunk_size: int = PREDICTION_STEPS
    n_action_steps: int = SERVE_STEPS
    image_height: int = 180
    image_width: int = 320
    pretrained_backbone_weights: str | None = None
    optimizer_lr: float = 1e-4
    optimizer_lr_backbone: float = 1e-5
    # ACT heads train from scratch. A separate authenticated local file initializes the CNN.
    initialize_imagenet_backbone: bool = False

    def validate_features(self) -> None:
        super().validate_features()
        if set(self.image_features) != set(IMAGE_FEATURES):
            raise ValueError('Expected three current and three goal camera features')
        if self.robot_state_feature is None or tuple(self.robot_state_feature.shape) != (7,):
            raise ValueError('Expected seven measured state values')
        if self.action_feature is None or tuple(self.action_feature.shape) != (7,):
            raise ValueError('Expected seven absolute command values')
        if self.pretrained_backbone_weights is not None or self.vision_backbone != 'resnet18':
            raise ValueError('Goal ACT requires offline ResNet18 initialization')
        if self.chunk_size != PREDICTION_STEPS or self.n_action_steps != SERVE_STEPS:
            raise ValueError('Goal ACT must predict 32 and serve 16 steps')
        if min(self.image_height, self.image_width) < 32:
            raise ValueError('Goal ACT requires images at least 32 pixels in each dimension')
