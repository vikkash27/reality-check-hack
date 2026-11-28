"""Stage pure visual/text/state action data with explicit provenance partitions."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import numpy as np
from PIL import Image

INDEX_SHA='71cd7d2ebd87ca251868572531126a94360fcae76ddce4dae35bb20819a76077'
VIEWS=('images.wrist','images.left','images.right','images.goal_wrist','images.goal_left','images.goal_right')


def dump(path,value):path.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n')


def save(root,name,records,images,states,actions,instructions,groups,seeds,frames):
    path=root/f'{name}.npz'
    arrays=dict(images=np.concatenate(images),state=np.concatenate(states),action=np.concatenate(actions),
                instruction=np.asarray(instructions),scene_group=np.asarray(groups),seed=np.asarray(seeds,np.int64),
                frame=np.asarray(frames,np.int32))
    n=len(arrays['frame'])
    if arrays['images'].shape!=(n,6,24,40,3) or arrays['state'].shape!=(n,7) or arrays['action'].shape!=(n,6,7):
        raise ValueError('Pure data shape mismatch')
    np.savez_compressed(path,**arrays)
    dump(root/f'{name}-rows.json',records)
    result=dict(file=path.name,sha256=sha256(path.read_bytes()).hexdigest(),windows=n,
        physical_parents=len(set(groups)),six_step_labels=n*6,images_shape=list(arrays['images'].shape),
        state_shape=list(arrays['state'].shape),action_shape=list(arrays['action'].shape),
        literal_instructions=len(set(instructions)),row_metadata=f'{name}-rows.json')
    print('READY',name,json.dumps(result),flush=True)
    return result


def main():
    p=argparse.ArgumentParser()
    for arg in ('original_index','cache','ledger','text_sidecar','new_cache','new_fit','output'):p.add_argument(arg,type=Path)
    p.add_argument('--reviewed',type=Path,nargs='+',required=True)
    a=p.parse_args();a.output.mkdir(parents=True,exist_ok=False)
    blob=a.original_index.read_bytes()
    if sha256(blob).hexdigest()!=INDEX_SHA:raise ValueError('Original fit membership changed')
    index=json.loads(blob);texts=json.loads(a.text_sidecar.read_text())
    if texts['index_sha256']!=INDEX_SHA:raise ValueError('Text sidecar mismatch')
    entries={e['seed']:e for shard in index['shards'] for e in shard['episodes']}
    partitions={};all_group_ids=set();seen_seed=set()
    images=[];states=[];actions=[];instructions=[];groups=[];seeds=[];frames=[];records=[]
    for seed in index['selected_train_seeds']:
        ep=json.loads((a.ledger/f'{seed}.json').read_text());entry=entries[seed];text=texts['parents'][str(seed)]
        if any(ep[k]!=v for k,v in entry.items()) or ep['instruction']!=text['instruction']:
            raise ValueError('Authoritative original episode identity changed')
        if ep['split']!='train' or not (ep['admitted'] and ep['replayed'] and ep['success'] and ep['decoys_clear']) or ep['protective_stop']:
            raise ValueError('Unsuccessful original row')
        path=a.cache/f'{seed}.npz'
        with np.load(path,allow_pickle=False) as z:
            n=len(z['frame']);images.append(z['images'].copy());states.append(z['state'].copy());actions.append(z['action'].copy())
            instructions.extend([text['instruction']]*n);groups.extend([text['scene_group']]*n);seeds.extend([seed]*n);frames.extend(z['frame'].tolist())
            phase={c['frame']:c['phase'] for c in ep['calls']}
            records.extend(dict(seed=seed,frame=int(t),scene_group=text['scene_group'],parent=text['parent'],
                instruction=text['instruction'],sampling_phase=phase[int(t)],cache_sha256=sha256(path.read_bytes()).hexdigest(),
                trajectory_sha256=entry['trajectory_sha256']) for t in z['frame'])
        seen_seed.add(seed);all_group_ids.add(text['scene_group'])
    partitions['original300']=save(a.output,'original300',records,images,states,actions,instructions,groups,seeds,frames)
    images=[];states=[];actions=[];instructions=[];groups=[];seeds=[];frames=[];records=[]
    new=json.loads((a.new_cache/'index.json').read_text());fit=json.loads(a.new_fit.read_text())
    for row in new:
        seed=row['seed'];group=f'fresh-teacher-{seed}'
        if seed in seen_seed or not row['exact_reexecution']:raise ValueError('New teacher overlap or failed replay')
        admission=next(r for r in fit['records'] if r['seed']==seed and r['admitted'])
        with np.load(Path(admission['source']).with_name('trajectory.npz'),allow_pickle=False) as old:
            phases=old['phase'].copy();actual=old['action'].copy()
        path=a.new_cache/f'{seed}.npz'
        with np.load(path,allow_pickle=False) as z:
            n=len(z['frame']);text=str(z['instruction'])
            for t,action in zip(z['frame'],z['action']):
                if not np.array_equal(action,actual[int(t):int(t)+6].astype(np.float32)):raise ValueError('New action label mismatch')
            images.append(z['images'].copy());states.append(z['state'].copy());actions.append(z['action'].copy())
            instructions.extend([text]*n);groups.extend([group]*n);seeds.extend([seed]*n);frames.extend(z['frame'].tolist())
            records.extend(dict(seed=seed,frame=int(t),scene_group=group,parent=group,instruction=text,
                sampling_phase=str(phases[int(t)]),cache_sha256=sha256(path.read_bytes()).hexdigest(),
                trajectory_sha256=row['original_trace_sha256']) for t in z['frame'])
        seen_seed.add(seed);all_group_ids.add(group)
    partitions['new20']=save(a.output,'new20',records,images,states,actions,instructions,groups,seeds,frames)
    images=[];native=[];full_actions=[];states=[];actions=[];instructions=[];groups=[];seeds=[];frames=[];records=[];excluded=[];unique=set();reviewed_groups=set()
    for manifest in a.reviewed:
        doc=json.loads(manifest.read_text());source=doc['source']
        for row in doc['windows']:
            if row['split']!='train' or row.get('catalog_split')=='validation':
                excluded.append(dict(file=row['file'],reason='validation-only',manifest=str(manifest)));continue
            parent=row['parent'];group=row['scene_group'];seed=row['seed']
            if seed in seen_seed:raise ValueError('Reviewed scene overlaps earlier partition')
            ep=source['episodes'].get(parent+'/'+row['variant'],source['episodes'].get(parent))
            if ep is None:raise ValueError('Reviewed episode admission absent')
            passed=(ep.get('replayed') and ep.get('physical',{}).get('accepted') and ep.get('physical',{}).get('released')) if 'physical' in ep else (ep.get('admitted') and ep.get('replayed') and ep.get('success') and ep.get('released') and ep.get('decoys_clear') and ep.get('stop') is None)
            if not passed:
                excluded.append(dict(file=row['file'],reason='unsuccessful or unverified',manifest=str(manifest)));continue
            identity=(group,parent,row['variant'],row['frame'],row['sha256'])
            if identity in unique:
                excluded.append(dict(file=row['file'],reason='duplicate',manifest=str(manifest)));continue
            unique.add(identity)
            path=manifest.parent/row['file'];raw=path.read_bytes()
            if sha256(raw).hexdigest()!=row['sha256']:raise ValueError('Reviewed window checksum changed')
            with np.load(path,allow_pickle=False) as z:
                state=z['state'];action=z['action']
                if state.shape!=(7,) or action.shape!=(16,7) or not np.isfinite(action).all() or np.max(abs(action[:,:6]))>.050001 or np.any((action[:,6]<0)|(action[:,6]>1)):raise ValueError('Reviewed action contract mismatch')
                views=[];tiny=[]
                for key in VIEWS:
                    array=z[key]
                    if array.shape!=(1,3,108,192) or array.dtype!=np.uint8:raise ValueError('Reviewed RGB mismatch')
                    image=array[0].transpose(1,2,0);views.append(image)
                    tiny.append(np.asarray(Image.fromarray(image).resize((40,24),Image.Resampling.BILINEAR)))
                images.append(np.asarray([tiny]));native.append(np.asarray(views));full_actions.append(action.copy())
                states.append(state[None]);actions.append(action[None,:6]);instructions.append(row['instruction']);groups.append(group);seeds.append(seed);frames.append(row['frame'])
                records.append(dict(seed=seed,frame=row['frame'],scene_group=group,parent=parent,variant=row['variant'],instruction=row['instruction'],
                    sampling_phase=row['phase'],window_sha256=row['sha256'],source_manifest=str(manifest),manifest_sha256=sha256(manifest.read_bytes()).hexdigest()))
            reviewed_groups.add(group)
    partitions['reviewed']=save(a.output,'reviewed',records,images,states,actions,instructions,groups,seeds,frames)
    np.savez_compressed(a.output/'reviewed-native-views.npz',images=np.stack(native),action16=np.stack(full_actions))
    dump(a.output/'excluded-rows.json',excluded)
    meta=dict(format='pure-camera-text-state-action-data-v1',index_sha256=INDEX_SHA,
        text_sidecar_sha256=sha256(a.text_sidecar.read_bytes()).hexdigest(),partitions=partitions,
        total_windows=sum(r['windows'] for r in partitions.values()),physical_parents=len(all_group_ids|reviewed_groups),
        camera_order=list(VIEWS),action_semantics='six commanded-target increments in radians plus absolute gripper opening',
        instruction='literal original text, with no route or context IDs',
        sampling_phase='training-only metadata in rows JSON; excluded from model input arrays',
        excluded_rows=len(excluded),reviewed_native=dict(file='reviewed-native-views.npz',images_shape=list(np.stack(native).shape),
            action16_shape=list(np.stack(full_actions).shape)),
        transformations='original/new compact arrays preserved byte-for-byte; reviewed native CHW108x192 retained separately and resized once to40x24 RGB with PIL bilinear for compact bundle')
    dump(a.output/'manifest.json',meta)
    print('COMPLETE',json.dumps(meta),flush=True)


if __name__=='__main__':main()
