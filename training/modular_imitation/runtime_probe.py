"""Fail early on installed LeRobot API drift; no model/GPU allocation is launched."""
from __future__ import annotations
import importlib.metadata
import inspect
import json
import shutil
from dataclasses import fields

PIN = '410c095eacc0011d998a73383eb94abed2715af0'


def probe(require_gpu=False, minimum_gpu_devices=2):
    import torch
    from lerobot.configs.train import TrainPipelineConfig
    from lerobot.configs.default import DatasetConfig
    from lerobot.configs.accelerator import AcceleratorConfig
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    version = importlib.metadata.version('lerobot')
    if version != '0.7.0':
        raise RuntimeError(f'Expected lerobot 0.7.0 ({PIN}), installed {version}')
    expected = {
        TrainPipelineConfig: {'save_freq', 'log_freq', 'num_workers', 'resume', 'accelerator', 'parallelism', 'batch_size', 'eval_steps'},
        DatasetConfig: {'root', 'repo_id', 'eval_split'},
        AcceleratorConfig: {'mixed_precision'},
    }
    for cls, names in expected.items():
        missing = names - {f.name for f in fields(cls)}
        if missing:
            raise RuntimeError(f'{cls.__name__}: missing required fields {sorted(missing)}')
    create = inspect.signature(LeRobotDataset.create)
    for name in ('repo_id', 'root', 'fps', 'features', 'use_videos'):
        if name not in create.parameters:
            raise RuntimeError(f'LeRobotDataset.create lacks {name}')
    for name in ('add_frame', 'save_episode', 'finalize'):
        if not callable(getattr(LeRobotDataset, name, None)):
            raise RuntimeError(f'LeRobotDataset lacks {name}')
    cli = shutil.which('lerobot-train')
    if not cli:
        raise RuntimeError('Installed lerobot-train entrypoint not found')
    if not shutil.which('torchrun'):
        raise RuntimeError('Installed torchrun entrypoint not found')
    import lerobot.scripts.lerobot_train as train_module
    source = inspect.getsource(train_module)
    if 'make_accelerator' not in source or 'accelerator.prepare' not in source:
        raise RuntimeError('Installed CLI does not expose audited distributed trainer')
    devices = torch.cuda.device_count()
    if require_gpu and (devices < minimum_gpu_devices or not torch.cuda.is_bf16_supported()):
        raise RuntimeError(f'ACT recipe requires {minimum_gpu_devices} visible bf16-capable CUDA devices')
    return {'lerobot_version': version, 'expected_source_pin': PIN, 'torch': torch.__version__,
            'cuda_devices': devices, 'cuda_device_names': [torch.cuda.get_device_name(index) for index in range(devices)],
            'train_cli': cli, 'dataset_create_signature': str(create),
            'installed_cli_sha256': __import__('hashlib').sha256(source.encode()).hexdigest()}

if __name__ == '__main__':
    print(json.dumps(probe(), indent=2))
