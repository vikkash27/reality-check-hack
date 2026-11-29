"""Explicit legacy-fixture -> four-class physical-support YOLO11 pose transfer.

No optimizer resume across a changed label schema. Shared trained tensors and
legacy landmark/class channels are preserved; only new capacity is initialized.
"""
from __future__ import annotations

import argparse
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
import re

CLASSES = ['fixture', 'bolt_post', 'nut_support', 'washer_support']
LEGACY_KEYPOINTS = ['block_top_0', 'block_top_1', 'block_top_2', 'block_top_3',
                    'bore_m16', 'bore_m24', 'bore_m30', 'hex_m24', 'hex_m30', 'hex_m36',
                    'tray_inner_0', 'tray_inner_1', 'tray_inner_2', 'tray_inner_3']
KEYPOINTS = LEGACY_KEYPOINTS + ['bolt_tip', 'bolt_under_head', 'nut_top_center', 'washer_top_center']


def transfer_state(source, target):
    """Return a copied target state and auditable exact/expanded tensor names.

    cv4 hidden width expands from42 to54 in YOLO11s. Preserve old subnetwork
    exactly by zeroing new fan-in connections to old outputs, not merely loading
    matching-shaped tensors (which would lose every trained landmark weight).
    """
    import torch
    if set(source) != set(target):
        raise ValueError('Architecture keys differ; explicit architecture review required')
    result = {key: value.clone() for key, value in target.items()}
    exact, expanded = [], []
    for key, old in source.items():
        new = result[key]
        if old.shape == new.shape:
            new.copy_(old); exact.append(key); continue
        if old.ndim != new.ndim or any(a > b for a, b in zip(old.shape, new.shape)):
            raise ValueError(f'Unsupported tensor shrink/layout: {key} {old.shape} -> {new.shape}')
        if re.search(r'\.cv4\.\d+\.', key):
            # Original outputs retain no influence from newly initialized hidden channels.
            if old.ndim > 1:
                new[:old.shape[0]].zero_()
            new[tuple(slice(0, n) for n in old.shape)].copy_(old)
        elif re.search(r'\.cv3\.\d+\.\d+\.(weight|bias)$', key) and old.shape[0] == 1 and new.shape[0] == 4 and old.shape[1:] == new.shape[1:]:
            new[0].copy_(old[0])  # fixture remains class0; three new scores retain initialization
        else:
            raise ValueError(f'Unreviewed nonmatching tensor: {key} {old.shape} -> {new.shape}')
        slices = tuple(slice(0, n) for n in old.shape)
        if not torch.equal(new[slices], old):
            raise AssertionError(f'Transfer changed legacy tensor {key}')
        expanded.append(dict(name=key, old=list(old.shape), new=list(new.shape)))
    return result, dict(exact_tensors=exact, expanded_tensors=expanded,
                        source_elements=sum(t.numel() for t in source.values()),
                        target_elements=sum(t.numel() for t in target.values()))


def build_transfer(checkpoint, output, *, expected_sha256, contract_path):
    import torch
    import ultralytics
    from ultralytics import YOLO
    from ultralytics.nn.tasks import PoseModel
    if ultralytics.__version__ != '8.4.216':
        raise RuntimeError('Transfer is pinned to Ultralytics8.4.216')
    checkpoint, output = Path(checkpoint), Path(output)
    digest = sha256(checkpoint.read_bytes()).hexdigest()
    if digest != expected_sha256:
        raise ValueError('Predecessor checksum mismatch')
    contract = json.loads(Path(contract_path).read_text())
    if contract['class_names'] != CLASSES or contract['keypoint_names'] != KEYPOINTS or contract['kpt_shape'] != [18, 3]:
        raise ValueError('Expanded model/data contract mismatch')
    if output.exists():
        raise FileExistsError('Use a unique immutable transfer output')
    old_yolo = YOLO(str(checkpoint), task='pose')
    old = old_yolo.model.cpu().float().eval()
    if list(old.kpt_shape) != [14, 3] or old.names != {0: 'fixture'}:
        raise ValueError(f'Expected trained legacy14/fixture model, got {old.kpt_shape}, {old.names}')
    source_epoch = old_yolo.ckpt.get('epoch')
    cfg = deepcopy(old.yaml)
    new = PoseModel(cfg, nc=4, data_kpt_shape=(18, 3), verbose=False).cpu().float().eval()
    new.names = dict(enumerate(CLASSES))
    state, receipt = transfer_state(old.state_dict(), new.state_dict())
    new.load_state_dict(state, strict=True)
    # Native outputs prove preserved boxes, fixture confidence and all14 landmarks.
    torch.set_num_threads(1)
    with torch.inference_mode():
        rgb = torch.linspace(0, 1, 3*64*64).reshape(1, 3, 64, 64)
        previous = old(rgb)[0]; current = new(rgb)[0]
    if current.shape[1] != 62 or not torch.isfinite(current).all():
        raise AssertionError('Expanded model output is invalid')
    errors = dict(box=float((previous[:,:4]-current[:,:4]).abs().max()),
                  fixture_class=float((previous[:,4:5]-current[:,4:5]).abs().max()),
                  legacy_landmarks=float((previous[:,5:47]-current[:,8:50]).abs().max()))
    if any(value > 1e-4 for value in errors.values()):
        raise AssertionError(f'Legacy forward transfer mismatch: {errors}')
    output.parent.mkdir(parents=True, exist_ok=True)
    old_yolo.model = new
    old_yolo.ckpt = dict(epoch=-1, optimizer=None, best_fitness=None, ema=None,
                         train_args=dict(task='pose', model='yolo11s-pose.yaml', imgsz=640),
                         predecessor_epoch=source_epoch, predecessor_sha256=digest)
    old_yolo.save(str(output))
    restored = YOLO(str(output), task='pose')
    if list(restored.model.kpt_shape) != [18, 3] or restored.names != dict(enumerate(CLASSES)):
        raise AssertionError('Saved checkpoint lost expanded schema')
    receipt.update(status='PASS', source_checkpoint=str(checkpoint), source_sha256=digest,
                   source_checkpoint_epoch_zero_based=source_epoch, output_checkpoint=str(output),
                   output_sha256=sha256(output.read_bytes()).hexdigest(),
                   contract_sha256=sha256(Path(contract_path).read_bytes()).hexdigest(),
                   release_sha256=contract['release_sha256'], output_channels=62,
                   legacy_forward_max_abs_error=errors, optimizer='new; changed output schema',
                   initialization='all legacy tensors and channels retained; new support capacity only initialized',
                   class_names=CLASSES,keypoint_names=KEYPOINTS,ultralytics=ultralytics.__version__)
    output.with_suffix('.transfer.json').write_text(json.dumps(receipt, indent=2)+'\n')
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--checkpoint-sha256', required=True)
    parser.add_argument('--contract', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(build_transfer(args.checkpoint, args.output,
          expected_sha256=args.checkpoint_sha256, contract_path=args.contract)), flush=True)


if __name__ == '__main__':
    main()
