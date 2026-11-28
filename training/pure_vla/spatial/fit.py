"""Train on original successful layouts and choose a snapshot by twelve separate validation layouts."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import time

import numpy as np
import torch
from torch.nn import functional as F

from ..model import tokenize
from .model import SpatialPolicy

SEED = 78226
NAMES = ("approach", "closing", "carry", "opening", "after_open", "late_closed", "other")


def label_bins(actions, masks, frame, steps, phase):
    """Training-only categories; targets themselves are always the real stored commands."""
    category = []
    previous = 1.
    closed_before = False
    for a, mask, t, stage in zip(actions, masks, frame, phase):
        g = a[mask, 6]
        # Successive recorded windows can be separated by unsampled steps.
        # A change across such a gap is a known difference between observed commands.
        seq = np.r_[previous, g]
        opens = np.any((seq[:-1] <= .35) & (seq[1:] >= .65))
        closes = np.any((seq[:-1] >= .65) & (seq[1:] <= .35))
        is_closed = float(g.mean()) < .35
        label = str(stage).split("/")[-1].lower()
        if opens:
            value = "opening"
        elif closes:
            value = "closing"
        elif closed_before and not is_closed:
            value = "after_open"
        elif is_closed and (steps - t <= 22 or any(s in label for s in ("release","lower","insert","align","drop"))):
            value = "late_closed"
        elif is_closed and any(s in label for s in ("lift","transfer","orient","pivot","carry","high")):
            value = "carry"
        elif not closed_before:
            value = "approach"
        else:
            value = "other"
        category.append(NAMES.index(value))
        closed_before |= np.any(g <= .35)
        previous = g[-1]
    return np.array(category, dtype=np.int64)


class Data:
    def __init__(self, root, records):
        arrays = {k: [] for k in ("current","state","actions","mask","group","category")}
        goals, text = [], []
        self.parents = []
        self.valid_rows = 0
        self.partials = 0
        self.late_windows = 0
        for i, r in enumerate(records):
            path = root / r["file"]
            if sha256(path.read_bytes()).hexdigest() != r["sha256"]:
                raise ValueError(f"Parent changed: {path}")
            with np.load(path, allow_pickle=False) as z:
                cur, goal = z["current"], z["goal"]
                state, actions, mask = z["state"], z["actions"], z["mask"]
                frame, phase = z["frame"], z["phase"]
                if str(z["instruction"]) != r["instruction"] or mask.dtype != bool:
                    raise ValueError("Changed text or target mask")
                if not np.all(mask[:,0]) or np.any(mask[:,1:] & ~mask[:,:-1]):
                    raise ValueError("Mask must encode valid target prefixes")
                n = len(cur)
                text.append(tokenize(r["instruction"]))
                goals.append(goal)
                arrays["current"].append(cur)
                arrays["state"].append(state)
                arrays["actions"].append(actions)
                arrays["mask"].append(mask)
                arrays["group"].append(np.full(n,i,dtype=np.int64))
                arrays["category"].append(label_bins(actions,mask,frame,r["steps"],phase))
                self.parents.append(r["scene_group"])
                self.valid_rows += int(mask.sum())
                self.partials += int((mask.sum(1)<6).sum())
                self.late_windows += int((r["steps"]-frame<=16).sum())
        self.group = np.concatenate(arrays["group"])
        self.category = np.concatenate(arrays["category"])
        self.index = [np.flatnonzero(self.category == i) for i in range(len(NAMES))]
        self.x = {k:torch.from_numpy(np.concatenate(v)).cuda() for k,v in arrays.items() if k!="category"}
        self.goal = torch.from_numpy(np.stack(goals)).cuda()
        self.text = torch.tensor(text,device="cuda")

    def inputs(self, idx):
        ids = torch.as_tensor(idx,device="cuda")
        group = self.x["group"][ids]
        return (self.x["current"][ids], self.goal[group], self.text[group], self.x["state"][ids]), self.x["actions"][ids], self.x["mask"][ids]

    def summary(self):
        return dict(parents=len(self.parents), windows=len(self.group), valid_rows=self.valid_rows,
                    partial_windows=self.partials, last16_windows=self.late_windows,
                    strata={n:len(v) for n,v in zip(NAMES,self.index)})


def per_window_loss(pred, truth, valid):
    # Mask both heads and the cumulative increments; padded rows contribute zero gradient.
    mask = valid.to(pred.dtype)
    count = mask.sum(dim=1)
    delta = (pred[...,:6] - truth[...,:6]) / .05
    joint = F.smooth_l1_loss(delta, torch.zeros_like(delta), reduction="none", beta=.14).mean(-1)
    joint = (joint * mask).sum(1) / count
    drift = (delta * mask[...,None]).sum(1).abs().mean(1) / count
    aperture = F.binary_cross_entropy(pred[...,6].clamp(1e-6,1-1e-6), truth[...,6], reduction="none")
    aperture = (aperture * mask).sum(1) / count
    return joint + .25 * drift + .55 * aperture, joint, aperture


@torch.inference_mode()
def validate(model, data, batch):
    model.eval()
    metrics=[]
    for start in range(0,len(data.group),batch):
        inputs,truth,mask = data.inputs(np.arange(start,min(start+batch,len(data.group))))
        out=model(*inputs)
        loss,joint,aperture = per_window_loss(out,truth,mask)
        metrics.append(torch.stack([loss,joint,aperture],dim=1).cpu().numpy())
    allmetrics=np.concatenate(metrics)
    parent_loss=np.mean([allmetrics[data.group==i,0].mean() for i in range(len(data.parents))])
    bins={name:float(allmetrics[ix,0].mean()) for name,ix in zip(NAMES,data.index) if len(ix)}
    return dict(score=float(.5*parent_loss+.5*np.mean(list(bins.values()))),parents_mean=float(parent_loss),
                joint=float(allmetrics[:,1].mean()),aperture=float(allmetrics[:,2].mean()),strata=bins)


def main(args):
    start=time.monotonic()
    manifest_path=args.data/"manifest.json"
    manifest=json.loads(manifest_path.read_text())
    membership=args.membership.read_bytes()
    if sha256(membership).hexdigest()!=args.membership_sha256:
        raise ValueError("Certified membership identity changed")
    audit=json.loads(membership)
    if sha256(manifest_path.read_bytes()).hexdigest()!=audit["prepared_sha256"]:
        raise ValueError("Data and target receipt disagree")
    retained={r["seed"]:r for r in audit["records"] if r["role"]=="retained"}
    by_split={"train":[],"validation":[]}
    for raw in manifest["records"]:
        if raw["seed"] not in retained:
            continue
        row=retained[raw["seed"]]
        if (raw["sha256"]!=row["prepared_sha256"] or raw["trajectory_sha256"]!=row["trajectory_sha256"]
                or raw["scene_group"]!=row["scene_group"] or raw["family"] not in ("bolt","fixture")
                or raw["family"]!=row["family"] or raw["split"]!=row["split"]):
            raise ValueError("Invalid retained training or validation layout")
        by_split[raw["split"]].append(raw)
    train_rows,val_rows=by_split["train"],by_split["validation"]
    if len(train_rows)!=201 or len(val_rows)!=8 or {r["scene_group"] for r in train_rows}&{r["scene_group"] for r in val_rows}:
        raise ValueError("Expected mutually exclusive sets of 201 and 8 retained physical layouts")
    train=Data(args.data,train_rows)
    val=Data(args.data,val_rows)
    args.out.mkdir(parents=True,exist_ok=False)
    torch.manual_seed(SEED)
    rng=np.random.default_rng(SEED)
    torch.set_float32_matmul_precision("high")
    model=SpatialPolicy().cuda()
    with torch.no_grad():
        model.state_mean.copy_(train.x["state"].mean(0))
        model.state_scale.copy_(train.x["state"].std(0).clamp_min(.04))
    opt=torch.optim.AdamW(model.parameters(),lr=.00065,weight_decay=.0007,fused=True)
    scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(opt,args.steps,eta_min=.000075)
    report=dict(format="pure-spatial-v1", gpu=torch.cuda.get_device_name(), torch=str(torch.__version__),
                seed=SEED, params=sum(p.numel() for p in model.parameters()),batch=args.batch,
                train=train.summary(),validation=val.summary(),training_index=manifest["index_sha256"],
                prepared_manifest_sha256=sha256(manifest_path.read_bytes()).hexdigest(),
                membership_sha256=args.membership_sha256, partitions=audit["partitions"],
                report_only_state=["sampling phase","applied target transitions","terminal mask"],
                validation_metric="equal parent-average and category-average masked imitation loss",
                initial_sha256=sha256(b"".join(p.detach().cpu().numpy().tobytes() for p in model.parameters())).hexdigest(),
                validations=[],precision="fp32 TF32-enabled matrix operations",optimizer="AdamW",
                trainable="all network weights", selected_step=None)
    print("DATA",json.dumps(report),flush=True)
    unique=np.zeros(len(train.group),dtype=bool)
    uniform=rng.permutation(len(unique))
    offset=0
    best=float("inf")
    begin=time.monotonic()
    active=[x for x in train.index if len(x)]
    for step in range(1,args.steps+1):
        model.train()
        n=args.batch//2
        base=uniform[offset:offset+n].tolist()
        offset+=len(base)
        if offset==len(uniform):
            uniform=rng.permutation(len(unique))
            offset=n-len(base)
            base.extend(uniform[:offset].tolist())
        bins=rng.integers(0,len(active),size=args.batch-n)
        ids=np.array(base+[rng.choice(active[j]) for j in bins])
        unique[ids]=True
        inputs,truth,mask=train.inputs(ids)
        out=model(*inputs)
        total=per_window_loss(out,truth,mask)[0].mean()
        opt.zero_grad(set_to_none=True)
        total.backward()
        norm=torch.nn.utils.clip_grad_norm_(model.parameters(),3)
        opt.step()
        scheduler.step()
        if step==1:
            report["first_update"]=dict(loss=float(total.detach()),gradient_norm=float(norm),
                                        examples=len(ids),valid_action_rows=int(mask.sum()))
            print("FIRST_UPDATE",json.dumps(report["first_update"]),flush=True)
        if step%250==0 or step==args.steps:
            metric=validate(model,val,args.batch)
            metric.update(step=step,last_train_loss=float(total.detach()),seen_windows=int(unique.sum()),
                          fit_seconds=time.monotonic()-begin)
            report["validations"].append(metric)
            print("VALIDATION",json.dumps(metric),flush=True)
            if metric["score"]<best or step==args.steps:
                filename=f"step-{step:05d}.pt"
                path=args.out/filename
                tmp=path.with_suffix(".tmp")
                torch.save(dict(format="pure-spatial-v1",model={k:v.detach().cpu() for k,v in model.state_dict().items()},
                                step=step,validation_score=metric["score"]),tmp)
                tmp.replace(path)
                metric["checkpoint"]=filename
                metric["sha256"]=sha256(path.read_bytes()).hexdigest()
                if metric["score"]<best:
                    best=metric["score"]
                    report["selected_step"]=step
                    report["selected_file"]=filename
                    report["selected_sha256"]=metric["sha256"]
                print("CHECKPOINT",json.dumps(dict(file=filename,sha256=metric["sha256"],step=step,
                             selected_step=report["selected_step"],score=metric["score"])),flush=True)
            (args.out/"report.json").write_text(json.dumps(report,indent=2))
    report.update(seen_windows=int(unique.sum()),seen_parents=len(set(train.group[unique])),
                  fit_seconds=time.monotonic()-begin,worker_seconds=time.monotonic()-start,
                  peak_gpu_bytes=torch.cuda.max_memory_allocated(),updates=args.steps)
    (args.out/"report.json").write_text(json.dumps(report,indent=2))
    print("DONE",json.dumps({k:report[k] for k in ("selected_file","selected_sha256","seen_windows","seen_parents","fit_seconds")}),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("data",type=Path)
    parser.add_argument("out",type=Path)
    parser.add_argument("--membership",type=Path,required=True)
    parser.add_argument("--membership-sha256",required=True)
    parser.add_argument("--steps",type=int,default=4000)
    parser.add_argument("--batch",type=int,default=96)
    main(parser.parse_args())
