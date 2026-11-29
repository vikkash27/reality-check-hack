"""Independent compact artifact audit; no source writes, generation or compute launch."""
from collections import Counter,defaultdict
from datetime import datetime,timezone
from hashlib import sha256
from pathlib import Path,PurePosixPath
import json, math, sys, tarfile
root=Path(sys.argv[1]); release_raw=(root/'release.json').read_bytes(); release=json.loads(release_raw)
assert release['status']=='APPROVED' and release['schema']=='physical-support-pose-compact-v1'
assert release['classes']==['fixture','bolt_post','nut_support','washer_support']
assert release['kpt_shape']==[18,3] and len(release['keypoint_names'])==18
expected_names=([f'block_top_{i}' for i in range(4)]+['bore_m16','bore_m24','bore_m30','hex_m24','hex_m30','hex_m36']+[f'tray_inner_{i}' for i in range(4)]+['bolt_tip','bolt_under_head','nut_top_center','washer_top_center'])
assert release['keypoint_names']==expected_names
assert release['images']=={'train':3600,'val':1200} and release['parents']=={'train':600,'val':200}
assert release['scanner']=={'missing':0,'found':4800,'empty':0,'corrupt':0}
assert release['parser_version']=='8.4.216'
assert release['parser_arguments']==dict(keypoint=True,num_cls=4,nkpt=18,ndim=3,single_cls=False)
assert release['source_approval_sha256']=='9fbdeafd07f2a88e18de41bae24dcdf1ab910a7e922ce6f539c06f00c673c4bd'
assert release['parent_split_sha256']=='562425888889dda8fe05c43efe29d0d993a473ac02b19f54cb1a9299649c801f'
assert release['panel_plan_sha256']=='c57ea287c968f2c1da1865a26bcdfc7bf17c874f8cb768ff27420f5143104228'
artifact_checks={}
for key in ('frames','host_metadata','labels_archive','baseline_comparison','panel_plan'):
    metadata=release[key]; path=root/Path(metadata['path']).name
    raw=path.read_bytes(); digest=sha256(raw).hexdigest()
    assert digest==metadata['sha256'] and len(raw)==metadata['bytes'],key
    artifact_checks[key]=dict(sha256=digest,bytes=len(raw),path=metadata['path'])
plan=json.loads((root/'panel-plan.json').read_bytes())
assert plan['panel_plan_sha256']==release['panel_plan_sha256']
selected={r['parent_id']:r for r in plan['parents']}; assert len(selected)==800
parent_map_path=Path(sys.argv[2]) if len(sys.argv)>2 else Path('/private/tmp/support-expanded-successor-backup/parent-split.json')
parent_map_raw=parent_map_path.read_bytes()
assert sha256(parent_map_raw).hexdigest()==release['parent_split_sha256']; parent_map=json.loads(parent_map_raw)
frames=[json.loads(line) for line in (root/'frames.jsonl').read_text().splitlines()]
hosts=[json.loads(line) for line in (root/'host_metadata.jsonl').read_text().splitlines()]
assert len(frames)==len(hosts)==4800
counts=Counter();grouped=defaultdict(list); distinct=defaultdict(set); host_rows=Counter(); expected_labels={}; samples={}; max_projection_error=0.
for i,(frame,host_frame) in enumerate(zip(frames,hosts,strict=True)):
    parent=frame['parent_id']; split=frame['split']; row=selected[parent]; metadata=parent_map['parent_metadata'][parent]
    assert split==parent_map['parents'][parent]==row['split']
    assert frame['task_id']==row['task_id']==metadata['task_id'] and frame['room']==row['room']==metadata['room']
    assert type(frame['host_metadata_ref']) is int and frame['host_metadata_ref']==i
    for key in ('parent_id','split','role','view'):assert frame[key]==host_frame[key]
    assert frame['host_metadata_key']==f"{parent}/{frame['role']}/{frame['view']}"
    assert frame['source_manifest_sha256']==plan['source_manifests'][row['source']]
    stem=f"{parent}-{metadata['profile']}-{frame['role']}-{frame['view']}"
    assert frame['source_image']['path']==f"{metadata['source']}/segment/images/{metadata['source_split']}/{stem}.png"
    assert frame['source_image']['volume']=='rc-data'
    member=f'labels/{split}/{stem}.txt'; assert frame['label']['path'].endswith('/'+member)
    assert member not in expected_labels; expected_labels[member]=(frame['label']['sha256'],host_frame)
    grouped[parent].append((frame['role'],frame['view']))
    for ann in host_frame['instances']:
        cls=ann['class_name']; orientation=ann['physical_orientation'];host_rows[cls]+=1
        assert release['classes'][ann['class_id']]==cls
        assert ann['keypoints']['names']==release['keypoint_names']
        assert len(ann['keypoints']['visibility'])==len(ann['keypoints']['xy'])==18
        counts[f'hosts/{split}/{cls}']+=1; counts[f'host_orientation/{split}/{orientation}']+=1
        assert ann['goal_contact_host']==bool(ann['contact_goal_relations'])
        assert all(goal['on']==ann['host_name'] for goal in ann['contact_goal_relations'])
        if ann['goal_contact_host']:counts[f'contact_goal_hosts/{split}/{cls}']+=1
        rot=ann['host_world_rotation'];z=rot[2][0] if cls=='bolt_post' else abs(rot[2][2])
        if cls=='bolt_post': expected_orientation='upright_tip_up' if -z>=math.cos(math.pi/12) else ('upright_head_up' if z>=math.cos(math.pi/12) else ('lying' if abs(z)<=math.sin(math.pi/12) else 'tilted'))
        elif cls in ('nut_support','washer_support'):expected_orientation='flat' if z>=math.cos(math.pi/12) else ('edge' if z<=math.sin(math.pi/12) else 'tilted')
        else:expected_orientation='fixture'
        assert orientation==expected_orientation
        for face in ann['faces']:
            kp=face['keypoint'];vis=face['visibility'];slot=face['slot']
            assert kp==release['keypoint_names'][slot] and vis==ann['keypoints']['visibility'][slot]
            counts[f'visibility{vis}/{split}/{kp}']+=1
            if vis!=2:continue
            proof=face['visibility_proof'];assert proof['front_facing'] and proof['probes_visible']>=2
            if kp=='bolt_tip':assert proof['center_on_host_surface']
            assert sum(x['visible'] for x in proof['surface_evidence'][1:])==proof['probes_visible']
            for evidence in proof['surface_evidence']:
                if evidence['visible']:assert evidence['on_host'] and abs(evidence['first_visual_mesh_depth_m']-evidence['expected_camera_depth_m'])<=.003
            counts[f'visible_orientation/{split}/{orientation}/{kp}']+=1
            if ann['goal_contact_host']:counts[f'contact_goal_visible/{split}/{kp}']+=1
            role='goal_contact_host' if ann['goal_contact_host'] else ('clutter' if ann['host_role']=='clutter' else 'task_host')
            distinct[parent].update([f'visible_parents/{split}/{kp}',f'visible_host_class_parents/{split}/{cls}',f'visible_orientation_parents/{split}/{orientation}/{kp}',f'visible_contact_role_parents/{split}/{role}/{kp}'])
            cam=host_frame['camera'];xyz=[sum(cam['world_to_camera_R'][a][b]*face['world_m'][b] for b in range(3))+cam['world_to_camera_t'][a] for a in range(3)]
            homogeneous=[sum(cam['K'][a][b]*xyz[b] for b in range(3)) for a in range(3)]
            projected=[homogeneous[a]/homogeneous[2] for a in range(2)]
            error=max(abs(projected[a]-ann['keypoints']['xy'][slot][a]) for a in range(2)); max_projection_error=max(max_projection_error,error); assert error<1e-8
            sample_key=f'{split}/{kp}/{orientation}/{role}/{frame["role"]}/{frame["view"]}'
            if sample_key not in samples:samples[sample_key]=dict(frame=frame,host=ann,face=face,source_mask=host_frame['source_mask'],camera=host_frame['camera'])
for values in distinct.values():counts.update(values)
assert dict(counts)==release['counts'], {k:(counts[k],release['counts'].get(k)) for k in set(counts)|set(release['counts']) if counts[k]!=release['counts'].get(k)}
assert Counter(selected[p]['split'] for p in grouped)==Counter(release['parents'])
views={(r,v) for r in ('current','goal') for v in ('wrist','left','right')}
assert all(len(v)==6 and set(v)==views for v in grouped.values())
seen=set();label_rows=Counter()
with tarfile.open(root/'labels.tar.gz','r:gz') as archive:
    for member in archive:
        name=PurePosixPath(member.name); assert member.isfile() and not member.issym() and not member.islnk() and not name.is_absolute() and '..' not in name.parts
        assert member.name in expected_labels and member.name not in seen;seen.add(member.name)
        raw=archive.extractfile(member).read(); expected,host_frame=expected_labels[member.name];assert sha256(raw).hexdigest()==expected
        lines=raw.decode().splitlines(); assert len(lines)==len(set(lines))==len(host_frame['instances'])
        for line,ann in zip(lines,host_frame['instances'],strict=True):
            vals=list(map(float,line.split()));assert len(vals)==59 and all(math.isfinite(x) for x in vals);assert vals[0]==ann['class_id']
            x0,y0,x1,y1=ann['bbox_xyxy'];expect=[(x0+x1)/1280,(y0+y1)/720,(x1-x0)/640,(y1-y0)/360]
            for xy,vis in zip(ann['keypoints']['xy'],ann['keypoints']['visibility']):expect.extend([xy[0]/640 if vis else 0.,xy[1]/360 if vis else 0.,vis])
            assert max(abs(a-b) for a,b in zip(vals[1:],expect))<1e-12
            allowed={0:set(range(14)),1:{14,15},2:{16},3:{17}}[int(vals[0])]
            assert all(not vals[7+3*s] or s in allowed for s in range(18))
            label_rows[release['classes'][int(vals[0])]]+=1
assert seen==set(expected_labels) and len(seen)==4800 and label_rows==host_rows
assert release['baseline']['status']=='PASS' and release['baseline']['images']==120
assert release['baseline']['visibility_promotions']==[]
assert release['baseline']['transitions']=={'2_to_2':309,'1_to_1':139,'0_to_0':3}
parser_path=Path(sys.argv[3]) if len(sys.argv)>3 else Path('/private/tmp/support-expansion-parser-independent.json')
parser=json.loads(parser_path.read_bytes())
assert parser['parser_module_sha256']==release['parser_module_sha256']
producer_backup=Path(sys.argv[4]) if len(sys.argv)>4 else Path('/private/tmp/support-expanded-successor-backup/data_pipeline/modular_perception')
assert sha256((producer_backup/'support_compact.py').read_bytes()).hexdigest()==release['label_module_sha256']
assert sha256((producer_backup/'support_relabel.py').read_bytes()).hexdigest()==release['relabel_module_sha256']
receipt=dict(schema='support-pose-expansion-independent-readback-v1',status='PASS',utc=datetime.now(timezone.utc).isoformat(),release_sha256=sha256(release_raw).hexdigest(),artifacts=artifact_checks,parents=release['parents'],images=release['images'],verified_labels=len(seen),host_rows=dict(host_rows),scanner=release['scanner'],max_reprojection_error_pixels=max_projection_error,counts=dict(counts),all_declared_digests_match=True,all_six_view_parents_preserved=True,original_source_and_split_pins_preserved=True,limitations=['Cloud producer scanned all original RGB with pinned parser; independent readback downloads compact labels and metadata only.','Goal contact host denotes task intent and does not assert current contact.'])
(root/'independent-readback.json').write_text(json.dumps(receipt,indent=2)+'\n')
(root/'visible-sample-candidates.json').write_text(json.dumps(samples,indent=2)+'\n')
print(json.dumps({k:v for k,v in receipt.items() if k not in ('counts','artifacts')},indent=2))
