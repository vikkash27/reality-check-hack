"""Validate every generated definition and optionally reset once without rendering."""
from __future__ import annotations
import argparse
import hashlib
import json
import platform
import sys
import time
import traceback
from pathlib import Path


def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def validate_bundle(engine, bundle, reset=False, report=None, profile='eval', task_limit=None):
    engine=Path(engine).resolve(); bundle=Path(bundle).resolve()
    sys.path.insert(0,str(engine))
    import mujoco
    import numpy as np
    from rc_engine.packs import load_packs
    from rc_engine.tasks import Catalog
    from rc_engine.tasks.tabletop import TableTask, TabletopEnv
    from rc_engine.tasks.variation import load_eval_profile
    root=bundle/'packs'/'coverage'
    tasks=json.loads((root/'ours_coverage.json').read_text())['tasks']
    manifest=json.loads((bundle/'manifest.json').read_text())
    pack_root=engine.parent
    result={'schema_version':1,'check':'native_structural_and_reset_no_render',
      'input_code_revision':manifest['input_code_revision'],'generator_sha256':sha(Path(__file__).with_name('generate.py')),
      'validator_sha256':sha(__file__),'source_archive_sha256':manifest['source_archive_sha256'],
      'engine_path':str(engine),'pack_published_from':(pack_root/'PUBLISHED_FROM').read_text().strip() if (pack_root/'PUBLISHED_FROM').is_file() else None,
      'engine_files_sha256':{p:sha(engine/p) for p in ['rc_engine/tasks/tabletop.py','rc_engine/tasks/variation.py','rc_engine/packs.py']},
      'python':sys.version,'hardware':platform.platform(),'mujoco':mujoco.__version__,
      'coverage_pack_sha256':sha(root/'ours_coverage.json'),'train_pack_sha256':sha(bundle/'packs/train_v1/ours_coverage.json'),'profile_sha256':sha(root/'profiles/eval.json'),
      'profile':profile,'render':False,'tasks':[],'started_unix':time.time(),
      'reserved_seeds_consumed':[], 'scope':'Definitions and native resets only; no policy performance or rendered label validation.'}
    def save():
        if report:
            Path(report).parent.mkdir(parents=True,exist_ok=True)
            Path(report).write_text(json.dumps(result,indent=2)+'\n')
    for name in ['coverage','train_v1']:
        cat=Catalog(); ids=load_packs(bundle/'packs'/name,cat)
        result[name+'_load_packs_count']=len(ids)
    load_eval_profile(root)
    reserved=set(manifest['reserved_seeds']); meta={x['task_id']:x for x in manifest['tasks']}
    for raw in tasks[:task_limit]:
        row={'task_id':raw['task_id'],'structural_pass':False,'reset_pass':None}
        start=time.monotonic(); env=None
        try:
            definition=TableTask.from_json(raw); row['structural_pass']=True
            if reset:
                # Dedicated contract-validation range, outside all training/eval bands.
                seed=8000000+len(result['tasks'])
                assert seed not in reserved
                env=TabletopEnv(definition); env.render=False
                obs=env.reset(seed,options={'profile':profile})
                assert np.isfinite(env.data.qpos).all() and np.isfinite(env.data.qvel).all()
                row.update(reset_pass=True,seed=seed,instruction=env.spec.instruction,
                  room=env.episode.room,
                  qpos_sha256=hashlib.sha256(env.data.qpos.tobytes()).hexdigest())
        except Exception as exc:
            row['error']=f'{type(exc).__name__}: {exc}'; row['traceback']=traceback.format_exc()
            if reset: row['reset_pass']=False
        finally:
            if env: env.close()
        row['elapsed_seconds']=time.monotonic()-start
        result['tasks'].append(row); save()
        print(json.dumps({k:v for k,v in row.items() if k not in ('traceback','instruction')}),flush=True)
    result['task_count']=len(result['tasks']); result['structural_pass_count']=sum(x['structural_pass'] for x in result['tasks'])
    result['reset_pass_count']=sum(x['reset_pass'] is True for x in result['tasks'])
    result['failure_count']=sum('error' in x for x in result['tasks'])
    result['elapsed_seconds']=time.time()-result['started_unix']; save()
    return result

def main():
    p=argparse.ArgumentParser(__doc__); p.add_argument('--engine',type=Path,required=True)
    p.add_argument('--pack',type=Path,required=True,help='bundle root containing manifest.json and packs/')
    p.add_argument('--reset',action='store_true'); p.add_argument('--report',type=Path,required=True)
    p.add_argument('--profile',choices=['eval','public'],default='eval'); p.add_argument('--task-limit',type=int)
    a=p.parse_args(); r=validate_bundle(a.engine,a.pack,a.reset,a.report,a.profile,a.task_limit)
    print(json.dumps({k:r[k] for k in ['task_count','structural_pass_count','reset_pass_count','failure_count','elapsed_seconds']}))
    raise SystemExit(bool(r['failure_count']))
if __name__=='__main__': main()
