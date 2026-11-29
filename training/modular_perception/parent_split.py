"""Deterministic protected parent split for the certified68400-image cutoff."""
from collections import Counter,defaultdict
from hashlib import sha256
import json
from pathlib import Path

APPROVAL_SHA256='9fbdeafd07f2a88e18de41bae24dcdf1ab910a7e922ce6f539c06f00c673c4bd'
SELECTION_SEED='reality-check-certified68400-parent-val2520-v1'


def canonical(value):
    return json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False).encode()+b'\n'


def protection(row,heldout_tasks):
    office=row['room']=='office'
    combo=row['task_id'] in heldout_tasks
    if office and combo:return 'office_and_combo'
    if office:return 'office_only'
    if combo:return 'combo_only'
    return 'eligible'


def build_split(metadata_path,coverage_path,output_path,target_images=2520):
    if target_images%6 or not 2400<=target_images<=2700:
        raise ValueError('Validation must contain2400–2700images in whole six-view parents')
    metadata_raw=Path(metadata_path).read_bytes();metadata=json.loads(metadata_raw)
    coverage_raw=Path(coverage_path).read_bytes();coverage=json.loads(coverage_raw)
    if metadata['approval_sha256']!=APPROVAL_SHA256 or metadata['images']!=68400:
        raise ValueError('Wrong immutable certified cutoff')
    rows=metadata['parents'];by_id={row['parent_id']:row for row in rows}
    if len(rows)!=11400 or len(by_id)!=len(rows) or any(row['images']!=6 for row in rows):
        raise ValueError('Expected11400unique six-view parents')
    tasks={row['task_id'] for row in coverage['tasks']}
    heldout={row['task_id'] for row in coverage['tasks'] if row['v1_split']=='held_out'}
    strata=defaultdict(list);parents={};types=Counter();eligible_transfer=[]
    parent_metadata={}
    for row in rows:
        if row['task_id'] not in tasks or row['source_split'] not in ('train','val'):
            raise ValueError('Unknown task or source split')
        category=protection(row,heldout);types[category]+=1
        protected=category!='eligible'
        if protected and row['source_split']!='val':
            raise ValueError('Protected source parent already leaked into training')
        if not protected and row['source_split']=='val':eligible_transfer.append(row['parent_id'])
        if protected:
            strata[(row['task_id'],row['room'])].append(row['parent_id'])
            parents[row['parent_id']]='reserve'
        else:parents[row['parent_id']]='train'
        parent_metadata[row['parent_id']]={key:row[key] for key in ('task_id','room','seed','profile','source_split','source')}
        parent_metadata[row['parent_id']]['protection']=category
    if eligible_transfer:
        raise ValueError('Unexpected eligible transfers require an explicit revised cutoff decision')
    target=target_images//6
    if len(strata)>target or target>sum(map(len,strata.values())):
        raise ValueError('Cannot cover all protected task/room strata within target')
    # One parent per stratum, then Hamilton allocation over the remaining capacity.
    remaining=target-len(strata);capacity=sum(len(ids)-1 for ids in strata.values())
    quotas={key:1+(remaining*(len(ids)-1)//capacity) for key,ids in strata.items()}
    leftovers=target-sum(quotas.values())
    order=sorted(strata,key=lambda key:(-(remaining*(len(strata[key])-1)%capacity),key))
    for key in order[:leftovers]:quotas[key]+=1
    stratum_summary=[]
    for key in sorted(strata):
        ranked=sorted(strata[key],key=lambda parent:sha256((SELECTION_SEED+'|'+parent).encode()).hexdigest())
        for parent in ranked[:quotas[key]]:parents[parent]='val'
        stratum_summary.append(dict(task_id=key[0],room=key[1],protected_parents=len(ranked),active_val_parents=quotas[key]))
    counts=Counter(parents.values())
    if dict(counts)!=dict(train=6010,val=420,reserve=4970):
        raise ValueError(f'Unexpected parent totals {dict(counts)}')
    sources={row['source']:row['source_manifest_sha256'] for row in rows}
    result=dict(schema='modular-protected-parent-split-v1',split_id='certified68400-val2520-v1',
        source_approval_sha256=APPROVAL_SHA256,source_metadata_sha256=sha256(metadata_raw).hexdigest(),
        coverage_manifest_sha256=sha256(coverage_raw).hexdigest(),cutoff_images=68400,cutoff_parents=11400,
        target_validation_images=target_images,eligible_transfer_parents=0,
        parent_counts=dict(counts),image_counts={key:value*6 for key,value in counts.items()},
        protection_parent_counts=dict(types),held_out_rooms=['office'],held_out_tasks=sorted(heldout),
        selection_seed=SELECTION_SEED,
        strategy='Whole parents; one per protected task/room stratum; Hamilton remaining-capacity allocation; SHA256 parent ranking',
        unused_protected_reserve='Excluded from both fitting and active validation; never reassigned to training',
        sources=sources,parents=parents,parent_metadata=parent_metadata,strata=stratum_summary)
    output=Path(output_path);output.parent.mkdir(parents=True,exist_ok=True)
    raw=canonical(result)
    with output.open('xb') as stream:stream.write(raw)
    Path(str(output)+'.sha256').write_text(sha256(raw).hexdigest()+'\n')
    return result,sha256(raw).hexdigest()


def assign_parent(record,manifest):
    """B must call this guard on each original record before selecting any frames."""
    parent=record['parent_id'];expected=manifest['parent_metadata'][parent]
    actual=dict(task_id=record['task_id'],room=record['episode']['room'],seed=record['seed'],
                profile=record['profile'],source_split=record['split'])
    if any(actual[key]!=expected[key] for key in actual):
        raise ValueError('Parent record identity differs from immutable split metadata')
    assigned=manifest['parents'][parent]
    if assigned not in ('train','val','reserve'):
        raise ValueError('Unknown destination split')
    protected=actual['room'] in manifest['held_out_rooms'] or actual['task_id'] in manifest['held_out_tasks']
    if assigned=='train' and (protected or record['split']!='train'):
        raise ValueError('Protected or source-validation parent cannot enter training')
    if assigned in ('val','reserve') and not protected:
        raise ValueError('Protected validation/reserve expected')
    frames=record['frames']
    if len(frames)!=6 or {(f['role'],f['view']) for f in frames}!={
            (role,view) for role in ('current','goal') for view in ('wrist','left','right')}:
        raise ValueError('Every selected parent must retain all six views')
    if any(f['parent_id']!=parent or f['split']!=record['split'] for f in frames):
        raise ValueError('Source view/parent alignment changed')
    return assigned
