"""One ordinary fixed-batch SSD trainer; usable as a child on a shared GPU."""
from pathlib import Path
import json,sys
import modal
from data_pipeline.modular_perception.capture import write_json
from .image_index import verify_index
from .train import train
from .export import export_checkpoint


def run(config):
    dataset=Path(config['dataset']);output=Path(config['output']);output.mkdir(parents=True,exist_ok=True)
    volume=modal.Volume.from_name('rc-perception-models')
    digest,index=verify_index(dataset)
    def commit():volume.commit()
    write_json(output/'launch.json',config|dict(index_sha256=digest,counts=index['counts'],image_cache='SSD only',source_counts=index['source_counts']))
    commit()
    def early(row):
        if row['epoch']==8 and config['epochs']>8:
            descriptor=export_checkpoint(output/'weights/epoch7.pt',dataset,output/'epoch08-export',kind=config['kind'],early_epoch=8)
            commit();print(json.dumps(dict(event='epoch8_export_ready',job=config['job_id'],export=descriptor)),flush=True)
    train(dataset,output,f"/opt/weights/yolo11{config['family']}-{'seg' if config['kind']=='segment' else 'pose'}.pt",
          kind=config['kind'],epochs=config['epochs'],batch=config['batch'],imgsz=640,device='0',workers=config['workers'],
          resume=config.get('resume'),slow_epoch_seconds=float('inf'),commit=commit,initial_loss_scale=64,patience=6,
          require_update_proof=False,val_every=2,epoch_callback=early,image_cache=False,gpu_memory_fraction=config['memory_fraction'])
    latest=json.loads((output/'metrics.json').read_text())
    result=dict(status='PASS',kind=config['kind'],smoke=False,pilot_smoke_only=False,job_id=config['job_id'],
                snapshot_sha256=digest,metrics=latest,production_images=sum(index['counts'].values()))
    write_json(output/'wrapper_result.json',result);commit()
    result['export']=export_checkpoint(output/'weights/best.pt',dataset,output/'export',kind=config['kind'])
    commit();return result


if __name__=='__main__':print(json.dumps(run(json.loads(Path(sys.argv[1]).read_text())),allow_nan=False),flush=True)
