"""One bounded CPU batch of exact physical support pose labels."""
from pathlib import Path
import json
import sys
import time
from hashlib import sha256
import modal

ROOT=Path(__file__).resolve().parent.parent
sys.path.insert(0,str(ROOT/'rc-modal'))
from rc_modal import sim_image

app=modal.App('rc-physical-support-labels-v1')
source=modal.Volume.from_name('rc-data').read_only()
output=modal.Volume.from_name('rc-pose-support-v1',create_if_missing=True,version=2)
image=sim_image.add_local_file(ROOT/'rc-modal/rc_modal.py','/root/rc_modal.py')


@app.function(image=image,cpu=2,memory=4096,timeout=1800,retries=2,max_containers=1,
              volumes={'/data':source,'/pose-data':output},scaledown_window=2)
def render_batch(plan: dict):
    from data_pipeline.modular_perception.capture import render_shard,write_json
    from data_pipeline.modular_perception.support_validate import validate_support
    import numpy as np
    root=Path('/pose-data/frames')/plan['run_id']
    root.mkdir(parents=True,exist_ok=True)
    receipt=root/'batch-result.json'
    if receipt.exists():
        return json.loads(receipt.read_bytes())
    result=dict(schema='physical-support-pose-batch-v1',run_id=plan['run_id'],
        budget_ceiling_usd=1.,split_manifest_sha256=plan['split_manifest_sha256'],
        started=time.time(),shards=[],source_volume='rc-data',output_volume='rc-pose-support-v1')
    for job in plan['jobs']:
        directory=root/job['task']
        if not (directory/'manifest.json').exists():
            render_shard(job['task'],job['seeds'],'eval','/app/configs/modular_coverage/packs/coverage',
                directory,support_labels=True,parent_splits=job['parent_splits'])
        records=json.loads((directory/'records.json').read_bytes())
        comparison=[]
        for record in records:
            origin=job['sources'][record['parent_id']]
            prior=next(r for r in json.loads((Path(origin)/'records.json').read_bytes()) if r['parent_id']==record['parent_id'])
            for old,new in zip(prior['frames'],record['frames'],strict=True):
                assert old['role']==new['role'] and old['view']==new['view']
                assert old['parent_id']==new['parent_id']
                for a,b in zip(old['objects'],new['objects'],strict=True):
                    assert a['name']==b['name'] and np.allclose(a['world_position'],b['world_position'],atol=1e-7)
                    assert np.allclose(a['world_rotation'],b['world_rotation'],atol=1e-7)
                source_hash=sha256((Path(origin)/old['image']).read_bytes()).hexdigest()
                rgb_hash=sha256((directory/new['image']).read_bytes()).hexdigest()
                comparison.append(dict(parent=record['parent_id'],role=new['role'],view=new['view'],
                    source_image_sha256=source_hash,rgb_sha256=rgb_hash,identical_rgb=source_hash==rgb_hash))
        validation=validate_support(directory,root/'verification'/job['task'])
        lineage=dict(source_shards=job['sources'],frames=comparison)
        write_json(directory/'support-lineage.json',lineage)
        result['shards'].append(dict(path=str(directory),manifest_sha256=sha256((directory/'manifest.json').read_bytes()).hexdigest(),
            validation=validation,lineage_sha256=sha256((directory/'support-lineage.json').read_bytes()).hexdigest()))
        output.commit()
    result['finished']=time.time()
    write_json(receipt,result);output.commit()
    return result

# The pinned scanner is loaded as unchanged AST functions, requiring no Torch runtime.
compact_image=(image
    .add_local_file(ROOT/'docs/team/modular/lanes/POSE_V1/expansion/panel-plan.json','/app/support-panel.json')
    .add_local_file(ROOT/'docs/team/modular/lanes/POSE_V1/expansion/source-manifests.json','/app/support-source-manifests.json')
    .add_local_file('/private/tmp/seat-v1-ultralytics-8.4.216/ultralytics/data/utils.py','/app/pinned-ultralytics-data-utils.py'))


@app.function(image=compact_image,cpu=2,memory=4096,timeout=3600,startup_timeout=900,
              retries=2,max_containers=1,volumes={'/data':source,'/pose-data':output},scaledown_window=2)
def expand_compact():
    from data_pipeline.modular_perception.support_compact import compact_batch
    raw=Path('/app/support-panel.json').read_bytes()
    digest=sha256(raw).hexdigest()
    if digest!='c57ea287c968f2c1da1865a26bcdfc7bf17c874f8cb768ff27420f5143104228':
        raise ValueError('Unapproved production panel')
    plan=json.loads(raw)
    if plan['parent_counts']!={'train':600,'val':200} or len(plan['parents'])!=800:
        raise ValueError('Admission image bound changed')
    if len({row['parent_id'] for row in plan['parents']})!=800:
        raise ValueError('Duplicate parent in expansion')
    sources=Path('/app/support-source-manifests.json').read_bytes()
    if sha256(sources).hexdigest()!='c68b29804b815ca851cd7a8378d40901c6a72e18275927f0b16c8afa65dbf12a':
        raise ValueError('Source manifest registry changed')
    plan['source_manifests']=json.loads(sources)
    plan['source_manifests_sha256']=sha256(sources).hexdigest()
    plan['panel_plan_sha256']=digest
    return compact_batch(plan,output.commit,'/engine/rc_engine/assets/fasteners','/app/pinned-ultralytics-data-utils.py')
