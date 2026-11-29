"""Compact host-aware pose labels with immutable RGB references and resumable parents."""
import ast
from collections import Counter
from functools import lru_cache
from hashlib import sha256
import io
import json
import os
from pathlib import Path
import tarfile
import tempfile
import time

import numpy as np
from PIL import Image

from .capture import canonical, write_json
from .support_labels import SUPPORT_CLASSES, yolo_support_rows
from .support_relabel import VisualMeshes, relabel_frame


def pinned_parser(path):
    raw=Path(path).read_bytes();source=raw.decode();tree=ast.parse(source)
    functions={'verify_image_label','check_image','exif_size'}
    constants={'IMG_FORMATS','VID_FORMATS','FORMATS_HELP_MSG'}
    nodes=[node for node in tree.body if (isinstance(node,ast.FunctionDef) and node.name in functions) or
        (isinstance(node,ast.Assign) and any(isinstance(t,ast.Name) and t.id in constants for t in node.targets))]
    namespace=dict(np=np,Image=Image,os=os)
    exec(compile(ast.Module(body=nodes,type_ignores=[]),'pinned-ultralytics-8.4.216/data/utils.py','exec'),namespace)
    return namespace['verify_image_label'],sha256(raw).hexdigest()


def baseline_comparison(volume_root,meshes):
    root=Path(volume_root)/'frames/support-pose-v1-20261129a'
    result=Counter();anchors=Counter();examples=[];images=0
    for task in ['ours_washer_on_b30','ours_washer_on_b24','ours_pocket_n30','ours_washer_then_m30']:
        manifest=json.loads((root/task/'manifest.json').read_bytes())
        raw=(root/task/'records.json').read_bytes()
        if sha256(raw).hexdigest()!=manifest['files']['records.json']:
            raise ValueError('Baseline record hash mismatch')
        for record in json.loads(raw):
            for frame in record['frames']:
                mask_raw=(root/task/frame['instance_mask']).read_bytes()
                if sha256(mask_raw).hexdigest()!=manifest['files'][frame['instance_mask']]:
                    raise ValueError('Baseline mask hash mismatch')
                mask=np.asarray(Image.open(io.BytesIO(mask_raw)))
                new=relabel_frame(frame,mask,meshes)
                images+=1
                for old,current in zip(frame['support_instances'],new,strict=True):
                    if old['host_name']!=current['host_name']:
                        raise ValueError('Baseline host identity mismatch')
                    for before,after in zip(old['faces'],current['faces'],strict=True):
                        a,b=before['visibility'],after['visibility']
                        result[f'{a}_to_{b}']+=1;anchors[after['keypoint']]+=1
                        if a!=2 and b==2:
                            examples.append(dict(parent=record['parent_id'],view=frame['view'],role=frame['role'],
                                host=current['host_name'],keypoint=after['keypoint'],old=a,new=b,proof=after['visibility_proof']))
    return dict(status='PASS' if not examples else 'FAIL',images=images,transitions=dict(result),
                anchors=dict(anchors),visibility_promotions=examples,
                method='New support visibility requires front-facing solid probes, host pixels, first mesh ray depth within3mm; solid tip also center surface.')


@lru_cache(maxsize=12)
def read_source(source,manifest_hash):
    directory=Path(source);raw=(directory/'manifest.json').read_bytes()
    if sha256(raw).hexdigest()!=manifest_hash:
        raise ValueError('Source manifest changed: '+source)
    manifest=json.loads(raw);records=(directory/'records.json').read_bytes()
    if sha256(records).hexdigest()!=manifest['files']['records.json']:
        raise ValueError('Source records changed: '+source)
    task_raw=(directory/'task.json').read_bytes()
    if sha256(task_raw).hexdigest()!=manifest['files']['task.json']:
        raise ValueError('Source task metadata changed: '+source)
    return manifest,{record['parent_id']:record for record in json.loads(records)},json.loads(task_raw)


def attach_host_roles(annotations,task):
    goals=task.get('goals',[])
    if not all(isinstance(goal,dict) for goal in goals):
        raise ValueError('Unrecognised goal metadata; preserve exact host relations')
    for ann in annotations:
        name=ann['host_name'];rotation=np.asarray(ann['host_world_rotation'])
        contacts=[goal for goal in goals if goal.get('on')==name]
        own=[goal for goal in goals if goal.get('part')==name]
        ann['goal_contact_host']=bool(contacts)
        ann['contact_goal_relations']=contacts
        ann['own_goal_relations']=own
        if ann['class_name']=='bolt_post':
            z=float(rotation[2,0]);ann['bolt_axis_toward_head_world']=rotation[:,0].tolist()
            if -z>=np.cos(np.deg2rad(15)):
                orientation='upright_tip_up'
            elif z>=np.cos(np.deg2rad(15)):
                orientation='upright_head_up'
            elif abs(z)<=np.sin(np.deg2rad(15)):
                orientation='lying'
            else:
                orientation='tilted'
        elif ann['class_name'] in ('nut_support','washer_support'):
            z=abs(float(rotation[2,2]))
            orientation='flat' if z>=np.cos(np.deg2rad(15)) else ('edge' if z<=np.sin(np.deg2rad(15)) else 'tilted')
        else:
            orientation='fixture'
        ann['physical_orientation']=orientation


def count_annotations(annotations,split):
    count=Counter()
    for ann in annotations:
        count[f'hosts/{split}/{ann["class_name"]}']+=1
        count[f'host_orientation/{split}/{ann["physical_orientation"]}']+=1
        if ann['goal_contact_host']:
            count[f'contact_goal_hosts/{split}/{ann["class_name"]}']+=1
        for face in ann['faces']:
            count[f'visibility{face["visibility"]}/{split}/{face["keypoint"]}']+=1
            if face['visibility']==2:
                count[f'visible_orientation/{split}/{ann["physical_orientation"]}/{face["keypoint"]}']+=1
                if ann['goal_contact_host']:
                    count[f'contact_goal_visible/{split}/{face["keypoint"]}']+=1
                proof=face['visibility_proof']
                if not proof['front_facing'] or proof['probes_visible']<2:
                    raise ValueError('Unproven support visibility')
                if face['keypoint']=='bolt_tip' and not proof['center_on_host_surface']:
                    raise ValueError('Invisible solid tip center')
    return count


def process_parent(row,root,meshes,verify,tmp_image,plan):
    parent=row['parent_id'];split=row['split'];receipt=root/'parents'/f'{parent}.json'
    if receipt.exists():
        saved=json.loads(receipt.read_bytes())
        if saved['panel_plan_sha256']!=plan['panel_plan_sha256']:
            raise ValueError('Parent receipt belongs to another panel')
        for frame in saved['frames']:
            label=Path(frame['label']['path'])
            if sha256(label.read_bytes()).hexdigest()!=frame['label']['sha256']:
                raise ValueError('Committed label changed: '+str(label))
        return saved
    source=Path(row['source'])
    if not str(source).startswith('/data/frames/labels-corrected-wave-20261129a/'):
        raise ValueError('Unexpected source namespace')
    manifest_hash=plan['source_manifests'][str(source)]
    manifest,records,task=read_source(str(source),manifest_hash)
    record=records[parent]
    if record['task_id']!=row['task_id'] or record['seed']!=row['seed'] or record['episode']['room']!=row['room']:
        raise ValueError('Parent identity mismatch')
    if record['split']!=split or (split=='train' and row['room']=='office'):
        raise ValueError('Parent split reassignment forbidden')
    if len(record['frames'])!=6 or len({(f['role'],f['view']) for f in record['frames']})!=6:
        raise ValueError('A parent must contain six aligned role/view frames')
    frames=[];host_frames=[];counts=Counter();scans=Counter()
    for frame in record['frames']:
        image_path=source/frame['image'];image_raw=image_path.read_bytes()
        image_hash=sha256(image_raw).hexdigest()
        if image_hash!=manifest['files'][frame['image']]:
            raise ValueError('Source RGB hash mismatch: '+str(image_path))
        mask_path=source/frame['instance_mask'];mask_raw=mask_path.read_bytes()
        mask_hash=sha256(mask_raw).hexdigest()
        if mask_hash!=manifest['files'][frame['instance_mask']]:
            raise ValueError('Source mask hash mismatch: '+str(mask_path))
        mask=np.asarray(Image.open(io.BytesIO(mask_raw)))
        annotations=relabel_frame(frame,mask,meshes)
        attach_host_roles(annotations,task)
        counts.update(count_annotations(annotations,split))
        stem=Path(frame['image']).stem
        label=root/'labels'/split/(stem+'.txt');label.parent.mkdir(parents=True,exist_ok=True)
        label_bytes=('\n'.join(yolo_support_rows(annotations))+'\n').encode()
        label.write_bytes(label_bytes)
        tmp_image.write_bytes(image_raw)
        scan=verify((str(tmp_image),str(label),'compact18: ',True,4,18,3,False))
        nm,nf,ne,nc,msg=map_result(scan)
        scans.update(dict(missing=nm,found=nf,empty=ne,corrupt=nc))
        if nc or nm or msg:
            failure=dict(parent_id=parent,source_image=str(image_path),source_mask=str(mask_path),
                label=str(label),reason=msg,parser=dict(missing=nm,found=nf,empty=ne,corrupt=nc))
            write_json(root/'scanner_failure.json',failure)
            return dict(status='FAILED_INPUT',failure=failure)
        if sha256(tmp_image.read_bytes()).hexdigest()!=image_hash:
            raise ValueError('PNG verifier changed source bytes')
        host_frames.append(dict(parent_id=parent,split=split,role=frame['role'],view=frame['view'],
            camera=frame['camera'],source_mask=dict(path=str(mask_path),sha256=mask_hash),instances=annotations))
        frames.append(dict(parent_id=parent,split=split,task_id=row['task_id'],room=row['room'],role=frame['role'],view=frame['view'],
            source_image=dict(volume='rc-data',path=str(image_path),sha256=image_hash),
            source_manifest_sha256=manifest_hash,source_records_sha256=manifest['files']['records.json'],
            label=dict(volume='rc-pose-support-v1',path=str(label),sha256=sha256(label_bytes).hexdigest()),
            host_metadata_key=f'{parent}/{frame["role"]}/{frame["view"]}'))
    distinct=set()
    for host_frame in host_frames:
        for ann in host_frame['instances']:
            for face in ann['faces']:
                if face['visibility']==2:
                    distinct.add(f'visible_parents/{split}/{face["keypoint"]}')
                    distinct.add(f'visible_host_class_parents/{split}/{ann["class_name"]}')
                    distinct.add(f'visible_orientation_parents/{split}/{ann["physical_orientation"]}/{face["keypoint"]}')
                    role='goal_contact_host' if ann['goal_contact_host'] else ('clutter' if ann['host_role']=='clutter' else 'task_host')
                    distinct.add(f'visible_contact_role_parents/{split}/{role}/{face["keypoint"]}')
    counts.update(distinct)
    saved=dict(status='PASS',parent_id=parent,split=split,panel_plan_sha256=plan['panel_plan_sha256'],
        frames=frames,host_frames=host_frames,counts=dict(counts),scanner=dict(scans))
    receipt.parent.mkdir(parents=True,exist_ok=True)
    write_json(receipt,saved)
    return saved


def map_result(result):
    return (*[int(x) for x in result[5:9]],result[9])


def compact_batch(plan,commit,mesh_root,parser_path):
    root=Path('/pose-data/compact')/plan['run_id'];root.mkdir(parents=True,exist_ok=True)
    final=root/'release.json'
    if final.exists():return json.loads(final.read_bytes())
    write_json(root/'panel-plan.json',plan)
    meshes=VisualMeshes(mesh_root);verify,parser_hash=pinned_parser(parser_path)
    start=time.time()
    baseline=baseline_comparison('/pose-data',meshes)
    write_json(root/'baseline-comparison.json',baseline);commit()
    if baseline['status']!='PASS':return dict(status='FAILED_BASELINE',root=str(root),baseline=baseline)
    ordered=sorted(plan['parents'],key=lambda row:(row['source'],row['parent_id']))
    frames_path=root/'frames.jsonl';hosts_path=root/'host_metadata.jsonl'
    counts=Counter();scanner=Counter();parents=Counter();names=None;frame_index=0
    with tempfile.TemporaryDirectory(prefix='support-scan-') as temporary:
        tmp_image=Path(temporary)/'frame.png'
        with frames_path.open('wb') as frames,hosts_path.open('wb') as hosts:
            for index,row in enumerate(ordered):
                result=process_parent(row,root,meshes,verify,tmp_image,plan)
                if result['status']!='PASS':
                    commit();return result
                parents[result['split']]+=1;counts.update(result['counts']);scanner.update(result['scanner'])
                for frame,host in zip(result['frames'],result['host_frames'],strict=True):
                    frame['host_metadata_ref']=frame_index
                    frames.write(canonical(frame)+b'\n');hosts.write(canonical(host)+b'\n')
                    frame_index+=1
                    names=host['instances'][0]['keypoints']['names'] if host['instances'] else names
                if (index+1)%50==0:
                    frames.flush();hosts.flush()
                    write_json(root/'progress.json',dict(parents=index+1,total=len(ordered),elapsed_seconds=time.time()-start))
                    commit();print(json.dumps(dict(parents=index+1,total=len(ordered))),flush=True)
    archive=root/'labels.tar.gz'
    with tarfile.open(archive,'w:gz',compresslevel=6) as tar:
        for row in ordered:
            saved=json.loads((root/'parents'/f'{row["parent_id"]}.json').read_bytes())
            for frame in saved['frames']:
                path=Path(frame['label']['path']);tar.add(path,arcname=str(path.relative_to(root)),recursive=False)
    def artifact(path):return dict(path=str(path),sha256=sha256(path.read_bytes()).hexdigest(),bytes=path.stat().st_size)
    release=dict(schema='physical-support-pose-compact-v1',status='APPROVED',run_id=plan['run_id'],volume='rc-pose-support-v1',mount='/pose-data',
        source_approval_sha256=plan['source_approval_sha256'],parent_split_sha256=plan['parent_split_sha256'],panel_plan_sha256=plan['panel_plan_sha256'],
        panel_plan=artifact(root/'panel-plan.json'),frames=artifact(frames_path),labels_archive=artifact(archive),host_metadata=artifact(hosts_path),
        baseline_comparison=artifact(root/'baseline-comparison.json'),baseline=baseline,classes=list(SUPPORT_CLASSES),keypoint_names=names,kpt_shape=[18,3],
        parents=dict(parents),images={k:6*v for k,v in parents.items()},counts=dict(counts),scanner=dict(scanner),
        parser_version='8.4.216',parser_module_sha256=parser_hash,parser_arguments=dict(keypoint=True,num_cls=4,nkpt=18,ndim=3,single_cls=False),
        label_module_sha256=sha256(Path(__file__).read_bytes()).hexdigest(),relabel_module_sha256=sha256((Path(__file__).parent/'support_relabel.py').read_bytes()).hexdigest(),
        mesh_manifest_sha256=meshes.manifest_sha256,mesh_files_sha256=meshes.file_hashes(),started_unix=start,finished_unix=time.time(),
        visibility='Saved exact instance mask + camera/host pose + first-hit ray against pinned visual mesh, depth within3mm; front-facing2solid probes, bolt tip also center.',
        rgb='References only; every source RGB hash verified and PNG verified by pinned parser; no render/copy or split reassignment.',
        budget_ceiling_usd=1.,limitations=['200of420activevalidationparents; same immutable subset for fast/main.','Physical support pose labels are a separate18point4class head.','No policy training or measured manipulation result.'])
    write_json(final,release);commit()
    return release
