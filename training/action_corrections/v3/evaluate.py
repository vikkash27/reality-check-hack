"""Dev-only matched correction screen with newly authored reachable layouts."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
import json
from pathlib import Path
from random import Random
from .. import evaluate as harness
from ..panel import cases
from ..v2.model import FeedbackPolicy
from .model import PhasePolicy


def unfamiliar():
    for i,old in enumerate(cases('dev')):
        case=deepcopy(old);seed=7797100+i;rng=Random(seed)
        case.update(seed=seed,split='unfamiliar-dev',room=('office','workshop','real_cell','industrial_bay')[i%4])
        spawn=case['spec']['parts'][0]['spawn']
        spawn.update(xy=[.68+rng.uniform(-.035,.045),-.31+rng.uniform(-.035,.045)],
                     yaw_deg=rng.uniform(-150,150),jitter=[.006,.006])
        case['candidate_instruction']=case['spec']['instructions'][0]
        yield case


def run(parameters):
    case,source,calibration,model,out,mode=parameters
    harness.LearnedPolicy=(lambda root,visual=True:PhasePolicy(root)) if mode=='phase' else (lambda root,visual=True:FeedbackPolicy(root))
    return harness.run(parameters)


def main():
    p=argparse.ArgumentParser()
    for name in ('source','calibration','previous','phase','output'):p.add_argument(name,type=Path)
    a=p.parse_args()
    for bank,rows in [('dev',list(cases('dev'))),('unfamiliar-dev',list(unfamiliar()))]:
        jobs=[]
        for case in rows:
            jobs.extend([(case,a.source,a.calibration,a.previous,a.output/bank,'previous'),
                         (case,a.source,a.calibration,a.phase,a.output/bank,'phase')])
        with ProcessPoolExecutor(max_workers=3) as pool:results=list(pool.map(run,jobs))
        (a.output/bank/'index.json').write_text(json.dumps(results,indent=2)+'\n')


if __name__=='__main__':main()
