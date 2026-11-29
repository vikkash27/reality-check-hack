"""CPU-only early immutable best-checkpoint export inside its existing SSD container."""
from hashlib import sha256
from io import BytesIO
import json,sys,time
from pathlib import Path
import torch
import modal
from training.modular_perception.export import export_checkpoint
from data_pipeline.modular_perception.capture import write_json


def publish(job_id,kind):
    root=Path('/models').resolve();source=root/'training'/job_id
    best=source/'weights/best.pt'
    raw=best.read_bytes();checkpoint=torch.load(BytesIO(raw),map_location='cpu',weights_only=False)
    epoch=int(checkpoint.get('epoch',-1))+1
    if epoch<=0:
        # Completed native checkpoints are stripped; final wrapper result/export handles these.
        result=json.loads((source/'wrapper_result.json').read_text())
        epoch=int(result['metrics']['epoch']);weight=best;early=None
    else:
        weight=source/'weights'/f'epoch{epoch-1}.pt';early=epoch
        if sha256(weight.read_bytes()).hexdigest()!=sha256(raw).hexdigest():
            raise RuntimeError('Best changed while reading; retry the CPU publisher')
    config=json.loads((source/'launch.json').read_text());dataset=Path(config['dataset'])
    digest=sha256(weight.read_bytes()).hexdigest()
    output=root/'candidates'/job_id/f'epoch{epoch:04d}-{digest[:12]}'
    if (output/'candidate.json').exists():return json.loads((output/'candidate.json').read_text())
    exported=export_checkpoint(weight,dataset,output,kind=kind,early_epoch=early)
    rows=[json.loads(line) for line in (source/'epoch_metrics.jsonl').read_text().splitlines()]
    measured=next((row for row in rows if row['epoch']==epoch),None)
    result=dict(schema='modular-perception-candidate-v1',status='RUNNABLE_CANDIDATE',job_id=job_id,kind=kind,
        epoch=epoch,checkpoint_sha256=digest,checkpoint=str(output/'model.pt'),onnx=exported['onnx'],
        onnx_sha256=exported['onnx_sha256'],measured_epoch=measured,export=exported,
        thresholds=dict(object_confidence=.25,nms_iou=.7,keypoint_confidence=.5,status='Uncalibrated defaults; tune only on protected active validation'),
        integration='Observation-only sensor candidate behind fallback; no task-score claim',
        promotion='Not promoted. Root requires6/8zero-protective-stops and4/20actual completion.')
    write_json(output/'candidate.json',result)
    # Persist the exact path-sensitive data metadata for optimizer-preserving resumption.
    for filename in ('index.json','index.sha256','validation_parents.json'):
        target=source/('input-'+filename)
        if not target.exists():target.write_bytes((dataset/filename).read_bytes())
    modal.Volume.from_name('rc-perception-models').commit()
    return result


if __name__=='__main__':print(json.dumps(publish(sys.argv[1],sys.argv[2]),allow_nan=False),flush=True)
