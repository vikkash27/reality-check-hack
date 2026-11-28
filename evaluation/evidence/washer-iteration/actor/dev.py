import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
from actor import LearnedActor
from pure_run import development,run

if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('weights','casefile','output'):p.add_argument(k,type=Path)
    args=p.parse_args()
    if os.environ.get('RC_SAFETY_STOP')!='enforce':raise ValueError('Protective stops required')
    os.environ['RC_WEIGHTS_DIR']=str(args.weights)
    model=LearnedActor();model.load()
    case=development(args.casefile)['washer']
    run(model,sha256((args.weights/'model.npz').read_bytes()).hexdigest(),case,args.output)
    (args.output/'actor_diagnostics.json').write_text(json.dumps(model.diagnostics(),indent=2))
