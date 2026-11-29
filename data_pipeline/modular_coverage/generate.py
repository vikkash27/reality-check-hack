"""Generate team-authored task packs. No organiser assets are modified.

python -m data_pipeline.modular_coverage.generate --output configs/modular_coverage
"""
from __future__ import annotations
import argparse
import copy
import hashlib
import json
from pathlib import Path

BASE_REVISION = "f9b931eecc4407231d894b8780c8025e2bca1522"
BOLTS = ["bolt_m16x50", "bolt_m24x70", "bolt_m30x100"]
NUTS = ["nut_m24", "nut_m30", "nut_m36"]
WASHER = "washer_m33"
ORDER_HOLDOUT = {(BOLTS[0], NUTS[0]), (BOLTS[2], NUTS[2])}
WIDENED = json.loads(Path(__file__).with_name('source_profile.json').read_text())

def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def write_json(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")

def generate_tasks():
    """Use the user-supplied generator; preserve all supplied part/goal/spawn definitions."""
    from . import source_generator as source
    tasks = source.all_tasks()
    metadata=[]
    for task in tasks:
        by_id={p['id']:p['part'] for p in task['parts']}
        goals=task['goals']; parts=list(by_id.values())
        family=('washer_on_standing_bolt' if any(g.get('on') and not g.get('seat') for g in goals)
          else 'bolt_through_washer' if any(g.get('on') for g in goals)
          else 'standing_tray' if any(g.get('pose') for g in goals)
          else 'tray_hole_pair' if len(goals)==2 and any(g.get('seat')=='tray' for g in goals)
          else 'bolt_nut_pair' if len(goals)==2 and any(p in BOLTS for p in parts) and any(p in NUTS for p in parts)
          else 'bolt_pair' if len(goals)==2 and all(p in BOLTS for p in parts)
          else 'nut_pair' if len(goals)==2 else 'tray' if goals[0].get('seat')=='tray'
          else 'washer_hole' if by_id[goals[0]['part']]==WASHER else 'bolt_hole_decoy' if parts[0] in BOLTS else 'nut_pocket_decoy')
        # Four ordinary templates plus one withheld lexical or positional template.
        original=task['instructions'][0]
        task['instructions']=[original, 'Please '+original[0].lower()+original[1:],
          'Your task is to '+original[0].lower()+original[1:], 'Carefully '+original[0].lower()+original[1:]]
        held=[]
        for g in goals:
            target=by_id[g['part']]
            rivals=[p for p in parts if p!=target and p.split('_')[0]==target.split('_')[0]]
            if not rivals: continue
            target_name=source.name(target,parts)
            if target in BOLTS:
                size='shorter' if BOLTS.index(target)<BOLTS.index(rivals[0]) else 'longer'
                held.append(len(task['instructions']))
                task['instructions'].append(original.replace(target_name,'the '+size+' bolt'))
            held.append(len(task['instructions']))
            task['instructions'].append({'text':original.replace(target_name,'the '+source.kind(target)+' nearer the tray'),
              'when':['nearest:'+g['part']+':tray']})
            break
        # Exactly 20% held-out template entries; lexical and conditional templates
        # are always in that fifth, with extra train templates when both exist.
        if not held:
            held.append(len(task['instructions']))
            task['instructions'].append('For this task, '+original[0].lower()+original[1:])
        if len(held)==2:
            for prefix in ['Complete the task: ', 'Follow this instruction: ', 'In this scene, ', 'To finish, ']:
                task['instructions'].append(prefix+original[0].lower()+original[1:])
        reasons=[]
        if any(by_id[g['part']]=='nut_m24' and g.get('seat')=='hex_m24' for g in goals): reasons.append('m24_nut_pocket')
        if BOLTS[1] in parts and NUTS[2] in parts: reasons.append('m24_bolt_m36_nut_pair')
        if any(g.get('on') and not g.get('seat') and by_id[g['on']]==BOLTS[1] for g in goals): reasons.append('washer_onto_m24_bolt')
        if any(by_id[g['part']]==BOLTS[0] and g.get('pose')=='standing' for g in goals): reasons.append('m16_bolt_standing_tray')
        if family=='bolt_nut_pair' and task['ordered'] and tuple(parts[:2]) in ORDER_HOLDOUT: reasons.append('ordered_pair')
        metadata.append({'task_id':task['task_id'],'family':family,'parent_family':task['task_id'],
          'v1_split':'held_out' if reasons else 'train','held_out_reasons':reasons,'held_out_instruction_indices':held})
    assert len(tasks)==71 and len({t['task_id'] for t in tasks})==71
    return tasks,metadata

def evaluation_reservations(repo_root):
    sources = ['configs/evaluation.json','configs/stress_suite.json']
    reserved, ranges = set(range(900000,900200)), [[900000,900199]]
    def collect(node):
        if isinstance(node, dict):
            for key,value in node.items():
                if key == 'seed' and isinstance(value,int): reserved.add(value)
                elif key == 'seeds' and isinstance(value,list): reserved.update(v for v in value if isinstance(v,int))
                elif key == 'reserved_seed_range':
                    ranges.append(value); reserved.update(range(value[0],value[1]+1))
                else: collect(value)
        elif isinstance(node,list):
            for value in node: collect(value)
    pins=[]
    for source in sources:
        path=Path(repo_root)/source
        collect(json.loads(path.read_text())); pins.append({'path':source,'sha256':digest(path)})
    # Public practice is evaluation-only, including the explicitly reserved final bank.
    reserved.update(range(1000))
    return sorted(reserved), ranges, pins

def generate_bundle(output, repo_root):
    output=Path(output); tasks, meta=generate_tasks()
    reserved,ranges,pins=evaluation_reservations(repo_root)
    for name,training in [('coverage',False),('train_v1',True)]:
        selected=[]
        for task,m in zip(tasks,meta):
            if training and m['v1_split']!='train': continue
            task=copy.deepcopy(task)
            if training: task['instructions']=[x for i,x in enumerate(task['instructions']) if i not in m['held_out_instruction_indices']]
            selected.append(task)
        root=output/'packs'/name
        write_json(root/'ours_coverage.json',{'pack':'modular-coverage-v1-'+name,'tasks':selected})
        profile=copy.deepcopy(WIDENED)
        if training: profile['rooms'].remove('office')
        write_json(root/'profiles'/'eval.json', profile)
        (root/'tasks.txt').write_text(''.join(t['task_id']+'\n' for t in selected))
    for i,m in enumerate(meta):
        m['seed_bands']={'widened_start':100000+10000*i,'public_start':2000000+10000*i,'band_length':10000}
    source_pin=json.loads((Path(repo_root)/'configs/participant_pack.json').read_text())
    manifest={'schema_version':1,'id':'modular-coverage-v1','input_code_revision':BASE_REVISION,
        'participant_pack':source_pin,'task_count':len(tasks),'tasks':meta,
        'source_archive_sha256':'95d3234b8f72976a1f053ce317825b7287c0b8b4e396b1dcb039481489506244',
        'source_generator_sha256':digest(Path(__file__).with_name('source_generator.py')),
        'generator_sha256':digest(__file__),'selection_sha256':digest(Path(__file__).with_name('selection.py')),
        'reserved_seeds':reserved,'reserved_ranges':ranges,'reservation_sources':pins,
        'v1_train_rooms':['workshop','industrial_bay','real_cell'], 'held_out_rooms':['office'],
        'ordered_holdout_pairs':[list(p) for p in sorted(ORDER_HOLDOUT)],
        'parent_policy':'task_id + seed + profile is an immutable parent; all frames, goal views, augmentations and trajectory windows inherit its split',
        'selection_policy':'train_v1 only; reject reserved seeds; reject actual office room under public profile; filter held-out instructions before reset; never select by outcome',
        'coverage_limits':['71 representative tasks cover every goal family, not all Cartesian combinations',
          'M33 washer onto M16 bolt excluded: washer bore exceeds bolt head across-flats',
          'Source: user rc-modal.zip sha256 95d3234b8f72976a1f053ce317825b7287c0b8b4e396b1dcb039481489506244; source_generator.py preserved verbatim',
          'Pair enumeration: 27 bolt/nut + 3 bolt/bolt + 3 nut/nut + 18 part-tray/bolt-hole'],
        'phrasing_holdout_fraction':.2,
        'sampling_targets':{'profiles':{'public':.5,'eval':.5},'clutter_counts':[.25,.35,.30,.10],
          'recovery_fraction':.15,'perturbation_fraction':.10,'note':'Targets only; engine actual distributions must be measured, not claimed as enforced.'}}
    write_json(output/'manifest.json',manifest)
    hashes={str(p.relative_to(output)):digest(p) for p in [output/'manifest.json', *sorted((output/'packs').rglob('*'))] if p.is_file()}
    write_json(output/'hashes.json', hashes)
    return manifest

def main():
    parser=argparse.ArgumentParser(__doc__); parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--repo-root',type=Path,default=Path(__file__).resolve().parents[2])
    args=parser.parse_args(); result=generate_bundle(args.output,args.repo_root)
    print(json.dumps({'task_count':result['task_count'],'train_tasks':sum(t['v1_split']=='train' for t in result['tasks']),'output':str(args.output)}))
if __name__=='__main__': main()
