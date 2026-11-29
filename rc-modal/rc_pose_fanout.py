"""Bounded missing-only fanout, preserving the existing immutable support-pose prefix."""
from pathlib import Path
from hashlib import sha256
import json, sys, time, tempfile, shutil
import modal
ROOT=Path('/Users/vikkash/.codex/worktrees/mod-seat-labels/reality-check-hack')
if modal.is_local():
    sys.path.insert(0,str(ROOT/'rc-modal'))
    from rc_seat_labels import compact_image
else:
    compact_image=None
app=modal.App('rc-physical-support-pose-tail-fanout-v1')
source=modal.Volume.from_name('rc-data').read_only()
output=modal.Volume.from_name('rc-pose-support-v1')
PANEL='c57ea287c968f2c1da1865a26bcdfc7bf17c874f8cb768ff27420f5143104228'
REGISTRY='c68b29804b815ca851cd7a8378d40901c6a72e18275927f0b16c8afa65dbf12a'
OLD='/pose-data/compact/support-pose-v1-expanded-20261129a'
NEW='/pose-data/compact/support-pose-v1-expanded-fanout-20261129a'
def load_plan():
    raw=Path('/app/support-panel.json').read_bytes();sources=Path('/app/support-source-manifests.json').read_bytes()
    assert sha256(raw).hexdigest()==PANEL and sha256(sources).hexdigest()==REGISTRY
    p=json.loads(raw);p.update(source_manifests=json.loads(sources),source_manifests_sha256=REGISTRY,panel_plan_sha256=PANEL)
    assert len(p['parents'])==800
    return p
@app.function(image=compact_image,cpu=2,memory=4096,timeout=600,startup_timeout=120,retries=0,max_containers=8,
              volumes={'/data':source,'/pose-data':output},scaledown_window=2)
def tail_shard(start:int,end:int,index:int):
    from data_pipeline.modular_perception.support_compact import process_parent,pinned_parser
    from data_pipeline.modular_perception.support_relabel import VisualMeshes
    from data_pipeline.modular_perception.capture import write_json
    assert 0<=start<end<=800 and end-start<=100 and 0<=index<8
    plan=load_plan();ordered=sorted(plan['parents'],key=lambda r:(r['source'],r['parent_id']))
    root=Path(NEW)/'shards'/f'{index:02d}';root.mkdir(parents=True,exist_ok=True)
    verify,_=pinned_parser('/app/pinned-ultralytics-data-utils.py');meshes=VisualMeshes('/engine/rc_engine/assets/fasteners')
    started=time.time();done=[]
    with tempfile.TemporaryDirectory() as td:
        for i in range(start,end):
            row=ordered[i]
            assert not (Path(OLD)/'parents'/f'{row["parent_id"]}.json').exists(), 'Original prefix overlaps fanout tail'
            result=process_parent(row,root,meshes,verify,Path(td)/'frame.png',plan)
            if result['status']!='PASS':output.commit();return result
            done.append(row['parent_id'])
            if len(done)%5==0:
                write_json(root/'progress.json',dict(done=len(done),total=end-start,start=start,end=end));output.commit()
                print(json.dumps(dict(shard=index,done=len(done),total=end-start)),flush=True)
    receipt=dict(status='PASS',start=start,end=end,index=index,parents=done,images=len(done)*6,seconds=time.time()-started,panel_plan_sha256=PANEL)
    write_json(root/'receipt.json',receipt);output.commit();return receipt
@app.function(image=compact_image,cpu=2,memory=4096,timeout=600,startup_timeout=120,retries=0,max_containers=1,
              volumes={'/data':source,'/pose-data':output},scaledown_window=2)
def consolidate(prefix:int,shards:list):
    from data_pipeline.modular_perception.support_compact import compact_batch
    from data_pipeline.modular_perception.capture import write_json
    output.reload();plan=load_plan();ordered=sorted(plan['parents'],key=lambda r:(r['source'],r['parent_id']))
    root=Path(NEW);root.mkdir(parents=True,exist_ok=True);(root/'parents').mkdir(parents=True,exist_ok=True)
    receipts={}
    for i,row in enumerate(ordered[:prefix]):receipts[row['parent_id']]=Path(OLD)/'parents'/f'{row["parent_id"]}.json'
    for idx in shards:
        sr=root/'shards'/f'{idx:02d}';r=json.loads((sr/'receipt.json').read_bytes());assert r['status']=='PASS'
        for parent in r['parents']:
            assert parent not in receipts
            receipts[parent]=sr/'parents'/f'{parent}.json'
    assert set(receipts)=={r['parent_id'] for r in ordered},f'Incomplete immutable panel {len(receipts)}/800'
    for parent,path in receipts.items():
        r=json.loads(path.read_bytes());assert r['status']=='PASS' and r['panel_plan_sha256']==PANEL
        for frame in r['frames']:
            old=Path(frame['label']['path']);raw=old.read_bytes();assert sha256(raw).hexdigest()==frame['label']['sha256']
            dest=root/'labels'/r['split']/old.name;dest.parent.mkdir(parents=True,exist_ok=True);dest.write_bytes(raw)
            frame['label']['path']=str(dest)
        write_json(root/'parents'/f'{parent}.json',r)
    output.commit();plan['run_id']=root.name
    return compact_batch(plan,output.commit,'/engine/rc_engine/assets/fasteners','/app/pinned-ultralytics-data-utils.py')
