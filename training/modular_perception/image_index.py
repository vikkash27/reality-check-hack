"""Immutable image lists from an already certified ALL-shard receipt; no RGB copy."""
from hashlib import sha256
import json
from pathlib import Path
from data_pipeline.modular_perception.capture import CLASSES, PACK_REVISION, write_json

APPROVAL_SHA='9fbdeafd07f2a88e18de41bae24dcdf1ab910a7e922ce6f539c06f00c673c4bd'


def build_index(approval_path,root,*,fast=False):
    approval_raw=Path(approval_path).read_bytes()
    if sha256(approval_raw).hexdigest()!=APPROVAL_SHA:raise ValueError('ALL receipt changed')
    approval=json.loads(approval_raw)
    if approval['status']!='APPROVED' or approval['participant_revision']!=PACK_REVISION:raise ValueError('Uncertified source')
    root=Path(root);root.mkdir(parents=True,exist_ok=False)
    run=Path(approval['run_root']).resolve()
    lists={(kind,split):[] for kind in ('segment','pose') for split in ('train','val')}
    light=[]
    counts={'train':0,'val':0,'test':0};parents={};sources=[]
    for source in approval['shards']:
        shard=Path(source['path']).resolve()
        if not shard.is_relative_to(run):raise ValueError('Source escapes certified run')
        raw=(shard/'manifest.json').read_bytes()
        if sha256(raw).hexdigest()!=source['manifest_sha256']:raise ValueError('Certified manifest changed')
        manifest=json.loads(raw)
        if manifest['label_writer_sha256']!=approval['label_writer_sha256']:raise ValueError('Writer mismatch')
        records=json.loads((shard/'records.json').read_text())
        if sha256((shard/'records.json').read_bytes()).hexdigest()!=manifest['files']['records.json']:raise ValueError('Parent metadata changed')
        for record in records:
            split=record['split']
            if split=='test':continue
            if record['parent_id'] in parents:raise ValueError('Duplicate parent')
            if record['episode']['room']=='office' and split=='train':raise ValueError('Office leaked')
            parents[record['parent_id']]=split
            light.append(dict(parent_id=record['parent_id'],split=split,room=record['episode']['room'],task_id=record['task_id'],shard=str(shard),names=[Path(f['image']).name for f in record['frames']],files=manifest['files']))
            for frame in record['frames']:
                if frame['split']!=split or frame['parent_id']!=record['parent_id']:raise ValueError('Split mismatch')
                stem=Path(frame['image']).name
                for kind in ('segment','pose'):
                    lists[kind,split].append(str(shard/kind/'images'/split/stem))
                counts[split]+=1
        sources.append(dict(path=str(shard),manifest_sha256=source['manifest_sha256']))
    if sum(counts.values())<53700 or not counts['train'] or not counts['val']:raise ValueError(f'Incomplete ALL cutoff:{counts}')
    source_counts=dict(counts)
    validation=choose_parents([r for r in light if r['split']=='val'],420)
    train_rows=[r for r in light if r['split']=='train']
    selected_train=choose_parents(train_rows,1000) if fast else train_rows
    chosen={'train':selected_train,'val':validation}
    lists={(kind,split):[] for kind in ('segment','pose') for split in ('train','val')}
    for split,rows in chosen.items():
        for row in rows:
            for kind in ('segment','pose'):
                lists[kind,split].extend(str(Path(row['shard'])/kind/'images'/split/name) for name in row['names'])
    counts=dict(train=len(selected_train)*6,val=len(validation)*6,test=0)
    validation_ids=sorted(row['parent_id'] for row in validation)
    write_json(root/'validation_parents.json',validation_ids)
    references=[]
    for split,rows in chosen.items():
        for row in rows:
            for name in row['names']:
                def source(kind,folder,suffix):
                    relative=f"{kind}/{folder}/{split}/{Path(name).stem}{suffix}"
                    return dict(path=str(Path(row['shard'])/relative),sha256=row['files'][relative])
                rgb=source('segment','images','.png')
                if rgb['sha256']!=source('pose','images','.png')['sha256']:raise ValueError('Head RGB disagreement')
                references.append(dict(parent_id=row['parent_id'],room=row['room'],task_id=row['task_id'],split=split,name=name,rgb=rgb,
                    segment=source('segment','labels','.txt'),pose=source('pose','labels','.txt')))
    write_json(root/'references.json',references)
    for kind in ('segment','pose'):
        directory=root/kind;directory.mkdir()
        for split in ('train','val'):(directory/(split+'.txt')).write_text('\n'.join(lists[kind,split])+'\n')
        config=dict(path=str(directory),train=str(directory/'train.txt'),val=str(directory/'val.txt'),names=list(CLASSES) if kind=='segment' else ['fixture'])
        if kind=='pose':config.update(kpt_shape=[14,3],flip_idx=list(range(14)))
        write_json(directory/'data.yaml',config)
    inventory={str(p.relative_to(root)):sha256(p.read_bytes()).hexdigest() for p in root.rglob('*') if p.is_file()}
    result=dict(schema='modular-certified-image-index-v1',approval_sha256=APPROVAL_SHA,
                counts=counts,source_counts=source_counts,parents=parents,sources=sources,files=inventory,
                fast_training_subset=fast,protected_reserve_images=source_counts['val']-counts['val'],
                validation_parent_sha256=sha256((root/'validation_parents.json').read_bytes()).hexdigest(),
                note='Every source shard already independently certified; only manifest/parent metadata checked here; no repeated raw-image audit or copy')
    write_json(root/'index.json',result)
    (root/'index.sha256').write_text(sha256((root/'index.json').read_bytes()).hexdigest()+'\n')
    return verify_index(root)


def verify_index(root):
    root=Path(root);raw=(root/'index.json').read_bytes();digest=sha256(raw).hexdigest()
    if digest!=(root/'index.sha256').read_text().strip():raise ValueError('Image index changed')
    data=json.loads(raw)
    if data['schema']!='modular-certified-image-index-v1' or data['approval_sha256']!=APPROVAL_SHA:raise ValueError('Wrong ALL cutoff')
    for name,value in data['files'].items():
        path=(root/name).resolve()
        if not path.is_relative_to(root.resolve()) or sha256(path.read_bytes()).hexdigest()!=value:raise ValueError('Image list changed')
    return digest,data


def choose_parents(rows,count):
    """Stable round-robin room/task strata; never changes a parent's source split."""
    buckets={}
    for row in rows:buckets.setdefault((row['room'],row['task_id']),[]).append(row)
    for key in buckets:buckets[key].sort(key=lambda row:sha256(('v0-active-20261129:'+row['parent_id']).encode()).hexdigest())
    keys=sorted(buckets,key=lambda key:sha256(str(key).encode()).hexdigest())
    chosen=[]
    while len(chosen)<count:
        advanced=False
        for key in keys:
            if buckets[key]:chosen.append(buckets[key].pop(0));advanced=True
            if len(chosen)==count:break
        if not advanced:raise ValueError('Insufficient eligible scene parents')
    return chosen
