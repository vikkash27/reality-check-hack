"""Fit the replacement joint and aperture regressions from successful native teacher actions."""
import argparse
from collections import Counter
from hashlib import sha256
from itertools import groupby
import json
from pathlib import Path
import shutil

import numpy as np
from actor import dense, patches, points, poly, state_features, token, wrist_basis
from direct_policy import motion_basis


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def regress(x,y,ridge, robust):
    weights = np.ones(len(x))
    for _ in range(6):
        w = weights[:,None]
        fit = np.linalg.solve(x.T@(w*x) + np.eye(x.shape[1])*ridge,x.T@(w*y))
        err = np.linalg.norm(x@fit-y,axis=1)
        weights = np.minimum(1., robust / np.maximum(err, 1e-8))
    return fit


def fit(args):
    a = dict(np.load(args.frozen/"model.npz", allow_pickle=False))
    names = json.loads((args.frozen/"fit.json").read_text())["names"]
    frozen_hash = digest(args.frozen/"model.npz")
    if frozen_hash != "d430b8fa594170dfb19e4a18110bc684815f7a264d69ea84aaa4c1d1c0b1dfbb":
        raise ValueError("Wrong frozen actor")
    x, y, grips, cases = [], [], [], {}
    population = Counter()
    # Dense knots near terminal accuracy; broad knots across large transitions.
    knots = np.array([0,.012,.03,.06,.10,.14,.18,.23,.38,.65,1.2,2.5,6.])
    for p in sorted(args.data.glob("*.npz")):
        with np.load(p,allow_pickle=False) as d:
            if not d["success"] or float(d["tcp_force_n"])>=150:
                continue
            seed = int(d["seed"])
            if not 49502000 <= seed < 49502160:
                raise ValueError("Unexpected training parent")
            cases[seed] = digest(p)
            uv = points(patches(d["image"][0]),a)
            xy = np.stack([wrist_basis(uv[0,j])@a["wrist_map"][j] for j in range(2)]).ravel()
            heads = poly(xy)@a["joint"]
            text = token(str(d["instruction"]))
            mode, age = len(heads)-1, 0
            actions, states, commands = d["action"],d["state"],d["command"]
            tags = list(d["tag"]); labels = [tags[0], *tags[:-1]]
            measured = {}
            for tag, indexes in groupby(range(len(labels)),key=lambda k: labels[k]):
                ids = list(indexes)
                last = ids[-1]
                end = d["tick"][last]
                measured.update({i:commands[last]+actions[end:end+6,:6].sum(0) for i in ids})
            for i,t in enumerate(d["tick"]):
                command, state = commands[i], states[i]
                feats = state_features(heads,mode,age,t,state,command,heads[mode],text)
                next_mode = int(np.argmax(dense(a,feats,"trans")))
                age = age+6 if next_mode == mode else 6
                mode = next_mode
                desired = heads[mode]
                # Every target is the mean of actual applied increments for this decision.
                chunk = actions[t:t+6]
                if len(chunk) != 6:
                    continue
                err = desired[:6]-command
                if args.aligned:
                    # Use teacher progress as a training quality check. A state at
                    # the measured endpoint can otherwise imply no action despite
                    # substantial error to an inaccurate inferred endpoint.
                    actual = measured[i]-command
                    if names[mode] != labels[i] or np.linalg.norm(err-actual) > .018 + .22*np.linalg.norm(actual):
                        continue
                    if np.linalg.norm(chunk[:,:6].mean(0)) < .0005 and np.linalg.norm(err) > .015:
                        continue
                x.append(motion_basis(err,knots))
                grips.append([1.,desired[6]])
                y.append(chunk.mean(axis=0))
                population[str(d["instruction"])] += 1
    x, y, grips = np.stack(x), np.stack(y), np.stack(grips)
    # Regularization controls underidentified off-axis gains; no built-in motor controller.
    if args.shared:
        # Learn one response for equal angular errors across the six joints.
        # The same coefficients are fitted against every applied joint channel.
        grouped = x.reshape(len(x),-1,6).transpose(0,2,1).reshape(-1,len(knots)-1)
        expected = y[:,:6].reshape(-1,1)
        gains = regress(grouped,expected,.001,.0004).ravel()
        axis_weights = np.vstack([np.eye(6)*gain for gain in gains])
    elif args.diagonal:
        axis_weights = np.zeros((x.shape[1],6))
        for j in range(6):
            axis_weights[j::6,j] = regress(x[:,j::6], y[:,j:j+1], .005,.001).ravel()
    else:
        axis_weights = regress(x,y[:,:6], .02,.0015)
    grip_weights = regress(grips,y[:,6:],.0001,.01).ravel()
    args.out.mkdir(parents=True,exist_ok=False)
    shutil.copyfile(args.frozen/"model.npz", args.out/"model.npz")
    np.savez_compressed(args.out/"direct.npz", joint=axis_weights,grip=grip_weights,knots=knots)
    cfg = dict(sha256=frozen_hash,direct_sha256=digest(args.out/"direct.npz"))
    (args.out/"config.json").write_text(json.dumps(cfg,indent=2))
    pred = np.column_stack([x@axis_weights,grips@grip_weights])
    report = dict(**cfg, method="robust ridge from teacher-applied chunk means",diagonal=bool(args.diagonal),shared=bool(args.shared),aligned=bool(args.aligned),
                  training_parents=len(cases),training_rows=len(y),training_parent_hashes=cases,
                  instruction_population=population,training_mae=np.abs(pred-y).mean(axis=0).tolist(),
                  min_output=pred.min(axis=0).tolist(),max_output=pred.max(axis=0).tolist())
    (args.out/"fit.json").write_text(json.dumps(report,indent=2))
    print(cfg,len(cases),len(y),report["training_mae"],flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    for key in ("data","frozen","out"):
        p.add_argument(key,type=Path)
    p.add_argument("--diagonal",action="store_true")
    p.add_argument("--shared",action="store_true")
    p.add_argument("--aligned",action="store_true")
    fit(p.parse_args())
