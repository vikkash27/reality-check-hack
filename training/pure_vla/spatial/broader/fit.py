"""Paired train-only future-state ablation over certified non-washer demonstration parents."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import time

import numpy as np
import torch
from ..fit import NAMES,SEED,per_window_loss,validate
from .future import FutureData,Scales,TrainingModel,auxiliary_loss

MEMBERSHIP="0f53bdbd4b3de72093b4e080e3130662f1177f1e307900215f1cd69e23e9d9fe"


def read_document(path,digest):
    raw=path.read_bytes()
    if sha256(raw).hexdigest()!=digest:
        raise ValueError(f"Manifest changed: {path}")
    return json.loads(raw)


def data_rows(root,membership,extra,extra_sha):
    cert=read_document(membership,MEMBERSHIP)
    original=read_document(root/"manifest.json",cert["prepared_sha256"])
    proofs={r["seed"]:r for r in cert["records"]}
    seen=set()
    forbidden_groups=set()
    forbidden_initial=set()
    train,val=[],[]
    for row in original["records"]:
        proof=proofs[row["seed"]]
        if row["trajectory_sha256"]!=proof["trajectory_sha256"] or row["sha256"]!=proof["prepared_sha256"]:
            raise ValueError("Original trajectory identity changed")
        if proof["role"]=="excluded_washer" or proof["split"]=="validation":
            forbidden_groups.add(proof["scene_group"])
            forbidden_initial.add(proof["initial_hash"])
        if proof["role"]=="excluded_washer":
            continue
        record={**row,"file":str(root/row["file"]),"data_source":"original"}
        (train if proof["split"]=="train" else val).append(record)
        seen.add(proof["trajectory_sha256"])
    if len(train)!=201 or len(val)!=8:
        raise ValueError("Unexpected baseline subset")
    manifest=read_document(extra/"manifest.json",extra_sha)
    for row in manifest["records"]:
        if row["split"]!="train":
            continue
        if (row["scene_group"] in forbidden_groups or row.get("initial_hash") in forbidden_initial
                or row["trajectory_sha256"] in seen):
            raise ValueError("Extra demonstration overlaps held-out parents or repeats a trajectory")
        assets=row["target_assets"]
        if not assets or any(not isinstance(a,str) or not a or "washer" in a.casefold() for a in assets):
            raise ValueError("Scored washer or unverified target asset in expansion")
        if row["steps"]<=0 or row["windows"]<=0:
            raise ValueError("Empty extra trajectory")
        file=(extra/row["file"]).resolve()
        if not file.is_relative_to(extra.resolve()):
            raise ValueError("Invalid expansion file path")
        train.append({**row,"file":str(file),"data_source":"expansion"})
        seen.add(row["trajectory_sha256"])
    if len(train)==201:
        raise ValueError("No extra verified examples")
    return train,val


def sampling_plan(data,steps,batch):
    rng=np.random.default_rng(SEED)
    active=[ix for ix in data.index if len(ix)]
    uniform=rng.permutation(len(data.group))
    cursor=0
    plan=np.empty((steps,batch),dtype=np.int32)
    for step in range(steps):
        n=batch//2
        rows=uniform[cursor:cursor+n].tolist()
        cursor+=len(rows)
        if cursor==len(uniform):
            uniform=rng.permutation(len(data.group))
            cursor=n-len(rows)
            rows.extend(uniform[:cursor].tolist())
        strata=rng.integers(0,len(active),size=batch-n)
        plan[step]=rows+[rng.choice(active[i]) for i in strata]
    return plan


def sample_report(data, records, plan):
    indices=plan.flatten()
    windows=np.bincount(indices,minlength=len(data.group))
    totals=np.bincount(data.group,weights=windows,minlength=len(records)).astype(int)
    groups={}
    for record,count in zip(records,totals):
        source=record["data_source"]
        groups.setdefault(source,Counter())[record["scene_group"]]+=int(count)
    family={}
    by_phase={}
    for source in sorted(groups):
        allowed=np.array([r["data_source"]==source for r in records])[data.group]
        selected=allowed[indices]
        source_bins=data.category[indices[selected]]
        by_phase[source]={n:int((source_bins==i).sum()) for i,n in enumerate(NAMES)}
        family[source]=dict(Counter())
        for r,n in zip(records,totals):
            if r["data_source"]==source:
                family[source][r["family"]]=family[source].get(r["family"],0)+int(n)
    info={}
    for source,counts in groups.items():
        v=np.array(list(counts.values()))
        info[source]=dict(draws=int(v.sum()),unique_groups=int((v>0).sum()),min=int(v.min()),
                          median=float(np.median(v)),max=int(v.max()),draws_by_group=dict(sorted(counts.items())))
    return dict(by_source=info,by_source_family=family,by_source_phase=by_phase,
                definition="Half uniform over all windows, half uniform over the seven observed action/phase bins. No source or family quota.")


def digest_weights(module):
    return sha256(b"".join(p.detach().cpu().numpy().tobytes() for p in module.parameters())).hexdigest()


def score_future(model,data,scales):
    model.eval()
    n=0
    q_error=0.
    grip_error=0.
    with torch.inference_mode():
        for i in range(0,len(data.group),96):
            ids=np.arange(i,min(i+96,len(data.group)))
            inp,_,_=data.inputs(ids)
            _,pred=model(*inp)
            valid=data.future_valid[ids]
            truth=data.future[ids][valid]
            pred=pred[valid]
            q_error+=(pred[:,:6]*scales.scale+scales.mean-truth[:,:6]).abs().sum().item()
            grip_error+=(pred[:,6].sigmoid()-truth[:,6]).abs().sum().item()
            n+=len(truth)
    return {"valid":n,"q_mae_rad":q_error/max(1,6*n),"measured_aperture_mae":grip_error/max(1,n)}


def run(args):
    start=time.monotonic()
    train_rows,val_rows=data_rows(args.original,args.membership,args.extra,args.extra_sha)
    train,val=FutureData(train_rows),FutureData(val_rows)
    scales=Scales.fit(train)
    plan=sampling_plan(train,args.steps,args.batch)
    sources=np.array([r["data_source"] for r in train_rows])[train.group]
    sampled=plan.flatten()
    torch.manual_seed(SEED)
    torch.set_float32_matmul_precision("high")
    model=TrainingModel().cuda()
    with torch.no_grad():
        model.policy.state_mean.copy_(train.x["state"].mean(0))
        model.policy.state_scale.copy_(train.x["state"].std(0).clamp_min(.04))
    opt=torch.optim.AdamW(model.parameters(),lr=.00065,weight_decay=.0007,fused=True)
    scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(opt,len(plan),eta_min=.000075)
    report=dict(format="pure-spatial-v1",aux_weight=args.aux,seed=SEED,batch=args.batch,steps=args.steps,
                gpu=torch.cuda.get_device_name(),torch=str(torch.__version__),train=train.summary(),validation=val.summary(),
                original_membership_sha256=MEMBERSHIP,extra_manifest_sha256=args.extra_sha,
                sampler_sha256=sha256(plan.astype("<i4").tobytes()).hexdigest(),sampled_sources=dict(Counter(sources[sampled].tolist())),
                sample_counts=sample_report(train,train_rows,plan),
                unique_windows=len(np.unique(sampled)),physical_groups=len(set(train.parents)),
                policy_initial_sha256=digest_weights(model.policy),auxiliary_initial_sha256=digest_weights(model.auxiliary),
                policy_params=sum(w.numel() for w in model.policy.parameters()),
                train_only_auxiliary_params=sum(w.numel() for w in model.auxiliary.parameters()),
                state_mean=model.policy.state_mean.tolist(),state_std=model.policy.state_scale.tolist(),
                future_q_mean=scales.mean.tolist(),future_q_scale=scales.scale.tolist(),
                valid_future_window_samples=int(train.future_valid[sampled].sum()),validations=[])
    print("SETUP",json.dumps(report),flush=True)
    args.output.mkdir(parents=True,exist_ok=False)
    begin=time.monotonic()
    best=float("inf")
    for step,ids in enumerate(plan,1):
        model.train()
        inputs,truth,valid=train.inputs(ids)
        action,future=model(*inputs)
        motor=per_window_loss(action,truth,valid)[0].mean()
        future_loss=auxiliary_loss(future,train.future[ids],train.future_valid[ids],scales)
        loss=motor+args.aux*future_loss
        opt.zero_grad(set_to_none=True)
        loss.backward()
        grad=torch.nn.utils.clip_grad_norm_(model.parameters(),3)
        opt.step()
        scheduler.step()
        if step==1:
            first=dict(step=step,motor=float(motor.detach()),future=float(future_loss.detach()),overall=float(loss.detach()),
                       grad_norm=float(grad),policy_after_update_sha256=digest_weights(model.policy))
            print("FIRST_UPDATE",json.dumps(first),flush=True)
            report["first_update"]=first
        if step%250 and step!=len(plan):
            continue
        metric=validate(model.policy,val,args.batch)
        metric.update(step=step,future=score_future(model,val,scales),fit_seconds=time.monotonic()-begin)
        report["validations"].append(metric)
        if metric["score"]<best or step==len(plan):
            file=f"step-{step:05d}.pt"
            path=args.output/file
            tmp=path.with_suffix(".tmp")
            # Only the motor policy is exported. The future estimator and its scales are train-only.
            torch.save(dict(format="pure-spatial-v1",model={k:v.detach().cpu() for k,v in model.policy.state_dict().items()},
                            step=step,validation_score=metric["score"]),tmp)
            tmp.replace(path)
            digest=sha256(path.read_bytes()).hexdigest()
            metric.update(file=file,sha256=digest)
            if metric["score"]<best:
                best=metric["score"]
                report.update(selected_file=file,selected_sha256=digest,selected_step=step)
            print("CHECKPOINT",json.dumps(dict(file=file,sha256=digest,step=step,score=metric["score"])),flush=True)
        (args.output/"report.json").write_text(json.dumps(report,indent=2))
    report.update(fit_seconds=time.monotonic()-begin,worker_seconds=time.monotonic()-start,
                  peak_gpu_bytes=torch.cuda.max_memory_allocated())
    (args.output/"report.json").write_text(json.dumps(report,indent=2))
    print("DONE",json.dumps({k:report[k] for k in ("selected_file","selected_sha256","sampler_sha256","fit_seconds")}),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    for name in ("original","membership","extra","output"):
        p.add_argument(name,type=Path)
    p.add_argument("--extra-sha",required=True)
    p.add_argument("--aux",type=float,choices=(0.,.15),required=True)
    p.add_argument("--steps",type=int,default=4000)
    p.add_argument("--batch",type=int,default=96)
    run(p.parse_args())
