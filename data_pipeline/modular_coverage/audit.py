"""Check source fidelity, phrase splits, seed reservations and room draws without generating data."""
import argparse
import json
import sys
from pathlib import Path
from .generate import digest
from .selection import training_parents
from .source_generator import all_tasks


def audit(bundle, engine):
    bundle=Path(bundle)
    manifest=json.loads((bundle/'manifest.json').read_text())
    full=json.loads((bundle/'packs/coverage/ours_coverage.json').read_text())['tasks']
    train=json.loads((bundle/'packs/train_v1/ours_coverage.json').read_text())['tasks']
    source=all_tasks(); by_id={t['task_id']:t for t in full}; training={t['task_id']:t for t in train}
    meta={t['task_id']:t for t in manifest['tasks']}; reserved=set(manifest['reserved_seeds'])
    assert len(full)==len(source)==71
    for original in source:
        recreated=by_id[original['task_id']]
        assert {k:v for k,v in original.items() if k!='instructions'}=={k:v for k,v in recreated.items() if k!='instructions'}
        assert recreated['instructions'][0]==original['instructions'][0]
    parent_ids=set(); rooms=set(); counts={'public':0,'eval':0}; held_rejections=0; phrase_entries=held_entries=0
    families={}
    for task in full:
        m=meta[task['task_id']];families[m['family']]=families.get(m['family'],0)+1
        phrase_entries+=len(task['instructions']);held_entries+=len(m['held_out_instruction_indices'])
        assert len(m['held_out_instruction_indices'])/len(task['instructions'])==.2
        if m['v1_split']!='train':
            assert task['task_id'] not in training
            try: training_parents(bundle,engine,task['task_id'],'eval',1)
            except ValueError: held_rejections+=1
            else: raise AssertionError('held-out task accepted')
            continue
        texts=training[task['task_id']]['instructions']
        assert texts==[text for i,text in enumerate(task['instructions']) if i not in m['held_out_instruction_indices']]
        assert all(not any(word in text.lower() for word in ['shorter','longer','nearer the tray']) for text in texts)
        for profile in ('public','eval'):
            rows=training_parents(bundle,engine,task['task_id'],profile,25)
            repeat=training_parents(bundle,engine,task['task_id'],profile,25)
            assert rows==repeat
            for row in rows:
                assert row['seed'] not in reserved and row['room']!='office'
                assert row['parent_id'] not in parent_ids
                parent_ids.add(row['parent_id']);rooms.add(row['room']);counts[profile]+=1
    for pin in manifest['reservation_sources']:
        assert digest(Path(__file__).resolve().parents[2]/pin['path'])==pin['sha256']
    sys.path.insert(0,str(Path(engine).resolve()))
    from rc_engine.tasks.tabletop import TableTask
    unsupported=next(t for t in source if t['task_id']=='ours_washer_on_b24')
    unsupported=json.loads(json.dumps(unsupported))
    unsupported['parts'][0]['part']='bolt_m16x50'
    try: TableTask.from_json(unsupported)
    except ValueError as exc: impossible=str(exc)
    else: raise AssertionError('M33-on-M16 unexpectedly accepted')
    result={'status':'PASS','source_geometry_preserved_tasks':71,'train_tasks':len(train),
      'held_out_tasks_rejected':held_rejections,'families':families,'phrase_entries':phrase_entries,
      'held_out_phrase_entries':held_entries,'held_out_phrase_fraction':held_entries/phrase_entries,
      'selected_parent_metadata_rows':len(parent_ids),'profiles':counts,'rooms':sorted(rooms),
      'reserved_seed_count':len(reserved),'reserved_seeds_selected':0,'office_parents_selected':0,
      'unsupported_m33_on_m16_engine_error':impossible,
      'scope':'Metadata selection only. No rendered scenes, images, trajectories or training generated.'}
    return result


def main():
    p=argparse.ArgumentParser(__doc__);p.add_argument('--bundle',type=Path,required=True)
    p.add_argument('--engine',type=Path,required=True);p.add_argument('--report',type=Path,required=True)
    a=p.parse_args();r=audit(a.bundle,a.engine);a.report.write_text(json.dumps(r,indent=2)+'\n');print(json.dumps(r))
if __name__=='__main__': main()
