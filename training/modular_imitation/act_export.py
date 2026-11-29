"""Create a self-contained ACT snapshot and independently measure action errors."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import shutil
import tempfile

from policy.backends.configuration_goal_act import (
    ACTION_SEMANTICS, IMAGE_FEATURES, PREDICTION_STEPS, RESNET_NAME, RESNET_SHA256, SERVE_STEPS,
)


def write_json(path, payload):
    path.write_text(json.dumps(payload, indent=2, allow_nan=False) + '\n')


def sha256(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def export_checkpoint(checkpoint, output, receipt):
    checkpoint, output = Path(os.path.abspath(checkpoint)), Path(output)
    if output.exists():
        raise FileExistsError(output)
    backlog = Path(os.environ['RC_ACT_BACKBONE']) / RESNET_NAME
    if sha256(backlog) != RESNET_SHA256:
        raise ValueError('Bundled ResNet18 checksum mismatch')
    with tempfile.TemporaryDirectory(prefix='.act-export-', dir=output.parent) as working:
        staged = Path(working) / 'export'
        model = staged / 'policy'
        model.mkdir(parents=True)
        for path in checkpoint.iterdir():
            if path.name in ('config.json', 'model.safetensors') or path.name.startswith('policy_'):
                shutil.copyfile(path, model / path.name)
        config_file = model / 'config.json'
        config = json.loads(config_file.read_text())
        if config.get('type') != 'goal_act' or config['chunk_size'] != PREDICTION_STEPS:
            raise ValueError('Checkpoint is not a G2 ACT policy')
        config.update(pretrained_backbone_weights=None, initialize_imagenet_backbone=False,
                      pretrained_path=None, pretrained_revision=None, push_to_hub=False)
        write_json(config_file, config)
        (staged / 'backbone').mkdir()
        shutil.copyfile(backlog, staged / 'backbone' / RESNET_NAME)
        (staged / 'backbone/ATTRIBUTION.txt').write_text(
            'Torchvision ResNet18, IMAGENET1K_V1. Source: https://download.pytorch.org/models/'
            f'{RESNET_NAME}\nSHA-256: {RESNET_SHA256}\n'
            'The deployment model includes the fitted backbone in policy/model.safetensors. '
            'The file here records the training initialization.\n'
        )
        for path in staged.rglob('*'):
            path.chmod(0o755 if path.is_dir() else 0o644)
        manifest = {'schema_version': 'rc-goal-act-v1', 'action_semantics': ACTION_SEMANTICS,
                    'predict_steps': PREDICTION_STEPS, 'serve_steps': SERVE_STEPS,
                    'checkpoint': checkpoint.parent.name, 'source': receipt,
                    'files_sha256': {str(p.relative_to(staged)): sha256(p) for p in staged.rglob('*') if p.is_file()}}
        write_json(staged / 'act_manifest.json', manifest)
        (staged / 'act_manifest.json').chmod(0o644)
        staged.chmod(0o755)
        staged.rename(output)
    return {'path': str(output), 'checkpoint': manifest['checkpoint'],
            'manifest_sha256': sha256(output / 'act_manifest.json'),
            'model_sha256': manifest['files_sha256']['policy/model.safetensors']}


def validate_partition(root, dataset, *, device, max_windows=32):
    """Score only the frozen separate validation root, using unnormalised targets."""
    import numpy as np
    import torch
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    from policy.backends.goal_act_runtime import GoalACTSnapshot

    root, dataset = Path(root), Path(dataset)
    snapshot = GoalACTSnapshot(root, device=device)
    marker = dataset / 'smoke_source.json'
    if marker.is_file():
        repo = json.loads(marker.read_text())['repo_id']
    else:
        conversion = json.loads((dataset.parent / 'conversion.json').read_text())
        if dataset.name != 'val':
            raise ValueError('Validation consumes a frozen F val partition')
        repo = conversion['partitions']['val']['repo_id']
    ds = LeRobotDataset(repo_id=repo, root=dataset, delta_timestamps={'action': [step / 20 for step in range(32)]})
    error_sum = torch.zeros(7)
    valid_count = 0
    goal_difference = None
    idx = np.linspace(0, len(ds) - 1, num=min(len(ds), max_windows), dtype=int)
    for index in idx:
        item = ds[int(index)]
        raw = {key: item[key] for key in ('observation.state', *IMAGE_FEATURES)}
        predicted = snapshot.predict(raw)[0][:SERVE_STEPS]
        mask = ~item['action_is_pad'][:SERVE_STEPS]
        teacher = item['action'][:SERVE_STEPS]
        error_sum += (teacher - predicted)[mask].abs().sum(dim=0)
        valid_count += int(mask.sum())
        if goal_difference is None:
            swapped = {**raw, IMAGE_FEATURES[0]: raw[IMAGE_FEATURES[3]], IMAGE_FEATURES[3]: raw[IMAGE_FEATURES[0]]}
            goal_difference = float((snapshot.predict(swapped)[0, :SERVE_STEPS] - predicted).abs().max())
    if valid_count == 0:
        raise ValueError('No valid targets in held-out validation')
    by_channel = (error_sum / valid_count).tolist()
    return {'windows': len(idx), 'valid_actions': valid_count, 'joint_mean_absolute_error_rad': by_channel[:6],
            'gripper_mean_absolute_error': by_channel[6], 'wrist_current_goal_swap_max_abs': goal_difference,
            'smoke_only': marker.is_file()}
