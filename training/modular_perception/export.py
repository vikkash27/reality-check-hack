"""Static FP32 ONNX export and actual held-out RGB inference for C's pure loader."""
from hashlib import sha256
import json
from pathlib import Path
import shutil
import time

from data_pipeline.modular_perception.capture import CLASSES, write_json
from .dataset import verify_snapshot


def export_checkpoint(checkpoint, dataset, output, *, kind, early_epoch=None):
    import numpy as np
    import onnx
    import onnxruntime as ort
    from PIL import Image
    from ultralytics import YOLO

    checkpoint, dataset, output = map(Path, (checkpoint, dataset, output))
    source = checkpoint.parent.parent
    if early_epoch is not None:
        if checkpoint.name!=f'epoch{early_epoch-1}.pt':raise ValueError('Early export requires immutable exact epoch checkpoint')
        manifest=json.loads((source/'training_manifest.json').read_text())
        result=dict(status='PASS',kind=manifest['kind'],snapshot_sha256=manifest['dataset_sha256'],pilot_smoke_only=False)
    else:
        result = json.loads((source / 'wrapper_result.json').read_text())
    if result['status'] != 'PASS' or result['kind'] != kind:
        raise ValueError('Export requires an actually passed same-kind training/smoke wrapper')
    if (dataset/'index.json').exists():
        from .image_index import verify_index
        snapshot_hash,snapshot=verify_index(dataset)
    else:
        snapshot_hash, snapshot = verify_snapshot(dataset)
    if snapshot_hash != result['snapshot_sha256']:
        raise ValueError('Checkpoint dataset and export dataset differ')
    output.mkdir(parents=True, exist_ok=False)
    copied = output / 'model.pt'
    shutil.copyfile(checkpoint, copied)
    model = YOLO(str(copied))
    names = [model.names[i] for i in range(len(model.names))]
    expected = list(CLASSES) if kind == 'segment' else ['fixture']
    if model.task != kind or names != expected:
        raise ValueError('Checkpoint task/class order differs from shared data contract')
    started = time.monotonic()
    exported = Path(model.export(format='onnx', opset=17, imgsz=640, batch=1,
        half=False, dynamic=False, nms=False, simplify=False, device='cpu'))
    onnx.checker.check_model(onnx.load(str(exported)))
    options = ort.SessionOptions()
    options.intra_op_num_threads = 4
    options.inter_op_num_threads = 1
    session = ort.InferenceSession(str(exported), options, providers=['CPUExecutionProvider'])
    if session.get_inputs()[0].shape != [1, 3, 640, 640]:
        raise ValueError('ONNX input must be static batch1 RGB640 FP32')
    images=([Path(x) for x in (dataset/kind/'val.txt').read_text().splitlines()[:3]] if (dataset/'index.json').exists() else sorted((dataset/kind/'images/val').glob('*.png'))[:3])
    if not images:
        raise ValueError('Need actual held-out RGB images for export verification')
    inference = []
    for path in images:
        image = Image.open(path).convert('RGB')
        width, height = image.size
        scale = min(640 / width, 640 / height)
        resized = image.resize((round(width*scale), round(height*scale)), Image.Resampling.BILINEAR)
        left = round((640-resized.width)/2-.1); top = round((640-resized.height)/2-.1)
        padded = Image.new('RGB', (640, 640), (114,114,114)); padded.paste(resized,(left,top))
        tensor = np.asarray(padded).transpose(2,0,1)[None].astype(np.float32) / 255.
        before = time.monotonic()
        values = session.run(None, {session.get_inputs()[0].name: tensor})
        elapsed = time.monotonic()-before
        if any(not np.isfinite(value).all() for value in values):
            raise ValueError('Nonfinite ONNX prediction on held-out RGB')
        inference.append(dict(image=str(path), seconds=elapsed,
            outputs=[dict(shape=list(v.shape), dtype=str(v.dtype)) for v in values]))
    source_manifest = json.loads((Path(snapshot['sources'][0]['path']) / 'manifest.json').read_text())
    training = json.loads((source / 'training_manifest.json').read_text())
    descriptor = dict(schema='modular-perception-onnx-v1', status='PASS', task=kind,
        production_eligible=not result.get('pilot_smoke_only', False),early_epoch=early_epoch,
        source_checkpoint=str(checkpoint), source_checkpoint_sha256=sha256(checkpoint.read_bytes()).hexdigest(),
        onnx=str(exported), onnx_sha256=sha256(exported.read_bytes()).hexdigest(),
        snapshot_sha256=snapshot_hash, training_manifest=training,
        class_names=names, keypoint_names=source_manifest['keypoint_names'] if kind=='pose' else None,
        input=dict(shape=[1,3,640,640], dtype='float32', color='RGB', normalization='divide by255',
                   resize='aspect-preserving letterbox640; centered114 padding; scaleup allowed'),
        outputs=[dict(name=v.name, shape=v.shape, dtype=v.type) for v in session.get_outputs()],
        output_layout=('xywh4,class_scores14,mask_coefficients32; prototype32x160x160' if kind=='segment'
                       else 'xywh4,fixture_score1,keypoints14x(x,y,confidence)'),
        opset=17, batch=1, half=False, dynamic=False, nms=False,
        verification='onnx.checker and finite actual held-out RGB CPU inference; no harness claim',
        heldout_inference=inference, export_seconds=time.monotonic()-started)
    write_json(output / 'export.json', descriptor)
    return descriptor
