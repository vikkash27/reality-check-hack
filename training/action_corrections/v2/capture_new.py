"""Observe exact successful teacher calls to add phase-aligned RGB/action windows."""
import argparse
import base64
from concurrent.futures import ProcessPoolExecutor
import io
import json
import os
from pathlib import Path
import sys
import numpy as np
from PIL import Image
from ..collect import run


def capture(parameters):
    entry,root,weights=parameters
    original=Path(entry['source'])
    case=json.loads(original.read_text())['case']
    source=root/'source'
    sys.path.insert(0,str(source.resolve()))
    from transfer_dispatch import policy
    base=policy.TransferDispatchPolicy
    seen={}
    class Observed(base):
        def act(self,obs):
            if obs['step'] not in seen:
                images=[]
                for field in ('images','goal'):
                    for view in ('wrist','left','right'):
                        with Image.open(io.BytesIO(base64.b64decode(obs[field][view]))) as im:
                            im=im.convert('RGB').resize((192,108),Image.Resampling.BILINEAR)
                            images.append(np.asarray(im.resize((40,24),Image.Resampling.BILINEAR)))
                seen[obs['step']]=dict(images=np.stack(images),
                    state=np.array([*obs['proprio']['joint_pos'],obs['proprio']['gripper']],np.float32))
            return super().act(obs)
    policy.TransferDispatchPolicy=Observed
    try:
        output=root/'v2/new-teacher-reexecution'
        new=run((case,source,output,weights))
        before=np.load(original.with_name('trajectory.npz'),allow_pickle=False)
        after=np.load(output/str(case['seed'])/'trajectory.npz',allow_pickle=False)
        for key in before.files:
            if not np.array_equal(before[key],after[key]):raise ValueError(f"Teacher changed {case['seed']} {key}")
        frames=sorted(t for t in seen if t+6<=len(before['action']))
        folder=root/'v2/new-call-cache'
        folder.mkdir(exist_ok=True)
        path=folder/f"{case['seed']}.npz"
        np.savez_compressed(path,images=np.stack([seen[t]['images'] for t in frames]),
            state=np.stack([seen[t]['state'] for t in frames]),
            action=np.stack([before['action'][t:t+6] for t in frames]).astype('float32'),
            frame=np.array(frames,np.int32),instruction=case['spec']['instructions'][0],job=case['job'])
        return dict(seed=case['seed'],job=case['job'],windows=len(frames),action_rows=6*len(frames),
                    original_trace_sha256=entry['trace_sha256'],exact_reexecution=True,cache=str(path.resolve()))
    finally:policy.TransferDispatchPolicy=base


def main():
    p=argparse.ArgumentParser()
    p.add_argument('root',type=Path)
    p.add_argument('weights',type=Path)
    args=p.parse_args()
    fit=json.loads((args.root/'weights-v1/fit.json').read_text())
    entries=[r for r in fit['records'] if r['admitted']]
    with ProcessPoolExecutor(max_workers=3) as pool:
        rows=list(pool.map(capture,[(r,args.root,args.weights) for r in entries]))
    (args.root/'v2/new-call-cache/index.json').write_text(json.dumps(rows,indent=2)+'\n')
    print('EXPORTED_PHASE_WINDOWS',len(rows),sum(r['windows'] for r in rows),flush=True)


if __name__=='__main__':main()
