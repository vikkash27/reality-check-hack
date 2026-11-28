"""Learn the action response on independent native executions of the frozen teacher."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import shutil

import numpy as np



def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def design(errors, bend, outer):
    r = np.max(np.abs(errors), axis=1)
    direction = errors / np.maximum(r[:,None], 1e-12)
    first = np.where(r < bend, r/bend, np.clip((outer-r)/(outer-bend),0.,1.))
    second = np.clip((r-bend)/(outer-bend),0.,1.)
    return np.concatenate([first[:,None]*direction,second[:,None]*direction],axis=1)


def train(args):
    files = sorted(args.data.glob("*.npz"))
    if len(files)!=24:
        raise ValueError("Finish all 24 planned train-data starts before fitting")
    x, y, fold, receipts = [], [], [], []
    for path in files:
        with np.load(path,allow_pickle=False) as d:
            seed = int(d["seed"])
            if not 49709200 <= seed < 49709224:
                raise ValueError("Unplanned source")
            eligible = bool(d["success"]) and str(d["protective_stop"])=="null" and float(d["force"])<150
            validation = (seed-49709200)%6 == 2
            receipts.append(dict(seed=seed,sha256=digest(path),accepted=eligible,validation=validation,
                                 force=float(d["force"]),success=bool(d["success"]),stop=json.loads(str(d["protective_stop"]))))
            if eligible:
                x.extend(d["error_grip"]);y.extend(d["applied"])
                fold.extend([validation]*len(d["tick"]))
    x,y,val = np.asarray(x),np.asarray(y),np.asarray(fold)
    if not val.any() or val.all():
        raise ValueError("Require disjoint fit and validation parents")
    # Select the response curve's bend using only the actual train command labels.
    # Fit every one of the twelve-to-six output coefficients by least squares.
    upper = max(1.,float(np.abs(x[~val,:6]).max())*1.1)
    def solve(bend):
        matrix = design(x[~val,:6],bend,upper)
        coef = np.linalg.lstsq(matrix,y[~val,:6],rcond=1e-10)[0]
        return float(np.square(matrix@coef-y[~val,:6]).mean()),coef
    left, right = .015, min(upper*.8,.8)
    for _ in range(7):
        grid = np.linspace(left,right,17)
        best = int(np.argmin([solve(b)[0] for b in grid]))
        left,right = grid[max(0,best-1)],grid[min(len(grid)-1,best+1)]
    bend = float(grid[best])
    _,weights=solve(bend)
    # The aperture has independently learned scale and bias.
    g=np.column_stack([np.ones(len(x)),x[:,6]])
    grip=np.linalg.lstsq(g[~val],y[~val,6],rcond=1e-12)[0]
    pred=np.column_stack([design(x[:,:6],bend,upper)@weights,g@grip])
    args.out.mkdir(parents=True,exist_ok=False)
    shutil.copyfile(args.frozen/"model.npz",args.out/"model.npz")
    np.savez_compressed(args.out/"direct.npz",joint=weights,grip=grip,knots=np.array([0.,bend,upper]))
    cfg=dict(sha256=digest(args.out/"model.npz"),direct_sha256=digest(args.out/"direct.npz"))
    (args.out/"config.json").write_text(json.dumps(cfg,indent=2))
    report=dict(**cfg,teacher="native execution of frozen learned endpoint policy",seeds=receipts,
                train_windows=int((~val).sum()),validation_windows=int(val.sum()),
                train_mae=np.abs(pred[~val]-y[~val]).mean(0).tolist(),
                validation_mae=np.abs(pred[val]-y[val]).mean(0).tolist(),
                validation_max=np.abs(pred[val]-y[val]).max(0).tolist(),
                learned_knots=[bend,upper], seven_raw_outputs=True)
    (args.out/"fit.json").write_text(json.dumps(report,indent=2))
    print(cfg,report["train_windows"],report["validation_windows"],report["learned_knots"],report["validation_mae"])


if __name__=="__main__":
    p=argparse.ArgumentParser()
    for k in ("data","frozen","out"):p.add_argument(k,type=Path)
    train(p.parse_args())
