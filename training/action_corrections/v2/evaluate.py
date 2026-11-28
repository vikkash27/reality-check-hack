"""Fixed v2 screens using the same native scoring, starts and force caps as v1."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
from .. import evaluate as harness
from ..panel import cases,public_cases,novel_cases
from .model import FeedbackPolicy


def new_combination():
    for i in range(4):
        seed=7796100+i
        text='Insert the M24 bolt into its matching hole, then seat the M36 nut in its matching hex pocket.'
        spec=dict(task_id='learned_v2_new_combination',kind='tabletop',visibility='public',
            instructions=[text],ordered=True,
            parts=[dict(id='part',part='bolt_m24x70',spawn=dict(xy=[.69+.012*i,-.29],jitter=[.006,.006],yaw_deg=35+22*i,pose='lying')),
                   dict(id='second',part='nut_m36',spawn=dict(xy=[.86,-.09-.009*i],jitter=[.006,.006],yaw_deg=-30+18*i,pose='lying')),
                   dict(id='decoy',part='washer_m33',spawn=dict(xy=[.49,-.37],jitter=[.006,.006],pose='lying'))],
            goals=[dict(part='part',seat='bore_m24'),dict(part='second',seat='hex_m36')],
            decoys=[dict(part='decoy',not_in=['tray','hex_m24','hex_m30','hex_m36','bore_m16','bore_m24','bore_m30'])])
        yield dict(seed=seed,split='combination',room=('office','workshop','real_cell','industrial_bay')[i],
                   job='m24-bore-then-m36-pocket',size=24,spec=spec,candidate_instruction=text)


def run(parameters):
    harness.LearnedPolicy=lambda root,visual=True:FeedbackPolicy(root)
    return harness.run(parameters)


def main():
    p=argparse.ArgumentParser()
    for name in ('source','calibration','model','output'):p.add_argument(name,type=Path)
    p.add_argument('--banks',nargs='+',default=['dev','final','public','combination'])
    p.add_argument('--modes',nargs='+',default=['learned'])
    p.add_argument('--workers',type=int,default=3)
    args=p.parse_args()
    for bank in args.banks:
        samples=list(new_combination() if bank=='combination' else novel_cases() if bank=='novel' else public_cases() if bank=='public' else cases(bank))
        folder=args.output/bank
        jobs=[(case,args.source,args.calibration,args.model,folder,mode) for case in samples for mode in args.modes]
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            results=list(pool.map(run,jobs))
        (folder/'index.json').write_text(json.dumps(results,indent=2)+'\n')


if __name__=='__main__':main()
