"""CPU-only immutable legacy B archive build and fresh-node acceptance."""
from datetime import datetime, timezone
import importlib.util
import json
import os
from pathlib import Path
import time
import uuid
import modal

ROOT = Path(__file__).resolve().parents[2] if modal.is_local() else Path('/app')
PLAN = ROOT/'.local/input-archive/plan.json'
CODE = ROOT/'data_pipeline/modular_perception/input_archive.py'
APP_NAME = 'rc-perception-input-archive-v1'
VOLUME_NAME = 'rc-perception-input-archives'
REVISION = 'legacy-b-certified456-map56242588-v1-20261129'
app = modal.App(APP_NAME)
source = modal.Volume.from_name('rc-data', create_if_missing=False)
archives = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True, version=2)
image = (modal.Image.debian_slim(python_version='3.11')
         .add_local_file(CODE,'/app/legacy_input_archive.py')
         .add_local_file(PLAN,'/app/plan.json'))


def module():
    import sys
    sys.path.insert(0,'/app')
    import legacy_input_archive
    return legacy_input_archive


@app.function(image=image,cpu=(8,8),memory=(8192,8192),timeout=3600,startup_timeout=900,
              retries=0,max_containers=1,scaledown_window=2,
              volumes={'/source':source.read_only(),'/archives':archives})
def build_archive():
    m=module()
    result=m.build('/app/plan.json','/source','/archives/'+REVISION,checkpoint=archives.commit)
    archives.commit()
    result['manifest_sha256']=m.digest_file('/archives/'+REVISION+'/manifest.json')
    result['volume']=VOLUME_NAME
    result['revision']=REVISION
    result['container_id']=os.environ.get('MODAL_TASK_ID')
    return result


@app.function(image=image,cpu=(16,16),memory=(16384,16384),timeout=1800,startup_timeout=900,
              retries=0,max_containers=1,scaledown_window=2,
              volumes={'/archives':archives.read_only()})
def accept_archive(manifest_sha256: str, workers: int=8, attempt: int=1):
    if attempt not in (1,2) or workers not in (8,16):
        raise ValueError('Only two reserved fresh CPU tests')
    m=module()
    result=m.accept('/archives/'+REVISION,'/tmp/accepted-'+uuid.uuid4().hex,
                    workers=workers,expected_manifest_sha=manifest_sha256)
    result.update(attempt=attempt,container_id=os.environ.get('MODAL_TASK_ID'),
                  app_name=APP_NAME,volume=VOLUME_NAME,revision=REVISION,
                  completed_utc=datetime.now(timezone.utc).isoformat())
    print(json.dumps(result),flush=True)
    return result
