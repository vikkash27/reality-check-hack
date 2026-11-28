"""One predeclared fit against the frozen broader action-only comparator."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import time

import numpy as np
import torch
from torch.nn import functional as F

from ..broader.fit import data_rows, digest_weights, sample_report, sampling_plan
from ..fit import SEED, per_window_loss, validate
from .labels import GroundingData
from .model import GroundedPolicy

PLAN = "5b375c442a93dfb0e2f7be91a6769384cb3c887cb97ef6633d4f21ab198850f8"
BASE = "2988ea85c33cb91b89e49a23818d23784cde828adce8fc1eaffc8dd9c79c0e09"
WEIGHT = .15


def location_loss(predicted, actual, mask):
    # Missing and ambiguous labels have no influence, including zero-filled array slots.
    valid_pred = predicted[mask]
    if len(valid_pred)==0:
        return valid_pred.sum()
    return F.smooth_l1_loss(valid_pred / .1, actual[mask] / .1, beta=.2)


@torch.inference_mode()
def localization_metrics(model, data):
    model.eval()
    ids = np.flatnonzero(data.valid_np)
    if len(ids)==0:
        return {"valid": 0}
    predicted, truth, links = [], [], []
    for ix in np.array_split(ids, max(1, int(np.ceil(len(ids)/96)))):
        inputs, _, _ = data.inputs(ix)
        fused = model.encode(*inputs)
        xyz = model.offset_head(fused).float() * model.offset_unit_m
        normal = model.actions_with_offset(fused, xyz)
        zeroed = model.actions_with_offset(fused, xyz * 0)
        predicted.append(xyz.cpu().numpy())
        truth.append(data.offset[ix].cpu().numpy())
        links.append((normal-zeroed).abs().mean(1).cpu().numpy())
    errors = np.concatenate(predicted) - np.concatenate(truth)
    lengths = np.linalg.norm(errors,axis=1)
    def metrics(mask):
        v=lengths[mask]
        return {"n":len(v),"median_m":float(np.median(v)),"mean_m":float(v.mean()),
                "p90_m":float(np.percentile(v,90))} if len(v) else {"n":0}
    n_views=data.in_frame[ids].sum(1)
    groups=data.group[ids]
    by_family={}
    for family in sorted({r["family"] for r in data.row_meta}):
        g=[i for i,r in enumerate(data.row_meta) if r["family"]==family]
        by_family[family]=metrics(np.isin(groups,g))
    return dict(valid=len(ids),overall=metrics(np.ones(len(ids),bool)),axis_mae_m=np.abs(errors).mean(0).tolist(),
                by_projecting_views={str(i):metrics(n_views==i) for i in range(4)},by_family=by_family,
                mean_absolute_change_when_zeroing_estimate_per_action_channel=np.concatenate(links).mean(0).tolist())


def run(args):
    begin=time.monotonic()
    train_rows,val_rows=data_rows(args.original,args.membership,args.extra,args.extra_sha)
    train=GroundingData(train_rows,args.labels,args.labels_sha)
    val=GroundingData(val_rows,args.labels,args.labels_sha)
    plan=sampling_plan(train,4000,96)
    plan_sha=sha256(plan.astype("<i4").tobytes()).hexdigest()
    torch.manual_seed(SEED)
    torch.set_float32_matmul_precision("high")
    model=GroundedPolicy().cuda()
    with torch.no_grad():
        model.state_mean.copy_(train.x["state"].mean(0))
        model.state_scale.copy_(train.x["state"].std(0).clamp_min(.04))
    initial=sha256(b"".join(v.detach().cpu().numpy().tobytes() for k,v in model.named_parameters()
                            if not k.startswith(("offset_head.","offset_logits.")))).hexdigest()
    if plan_sha!=PLAN or initial!=BASE or not train.valid_np.any():
        raise ValueError("Grounded fit requires the matched sampler, trunk and real localization supervision")
    opt=torch.optim.AdamW(model.parameters(),lr=.00065,weight_decay=.0007,fused=True)
    scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(opt,4000,eta_min=.000075)
    args.output.mkdir(parents=True,exist_ok=False)
    report=dict(seed=SEED,steps=4000,batch=96,format="pure-requested-part-v1",gpu=torch.cuda.get_device_name(),
                torch=str(torch.__version__),sample_counts=sample_report(train,train_rows,plan),
                sampler_sha256=plan_sha,policy_base_initial_sha256=initial,initial_sha256=digest_weights(model),
                labels_sha256=args.labels_sha,label_units="World metres, target body origin minus midpoint of native left_pad1/right_pad1",
                label_loss_weight=WEIGHT,train=train.summary(),validation=val.summary(),
                train_label_coverage=train.coverage_summary(),val_label_coverage=val.coverage_summary(),
                trainable_parameters=sum(p.numel() for p in model.parameters()),
                actual_labeled_draws=int(train.valid_np[plan].sum()),validations=[])
    print("COVERAGE",json.dumps({k:report[k] for k in ("gpu","sampler_sha256","train_label_coverage","val_label_coverage","actual_labeled_draws")}),flush=True)
    fit_start=time.monotonic()
    best=float("inf")
    for step,ids in enumerate(plan,1):
        model.train()
        inputs,actions,valid=train.inputs(ids)
        pred,xyz=model.actions_and_offset(*inputs)
        motor=per_window_loss(pred,actions,valid)[0].mean()
        location=location_loss(xyz,train.offset[ids],train.offset_valid[ids])
        loss=motor+WEIGHT*location
        opt.zero_grad(set_to_none=True)
        loss.backward()
        norm=torch.nn.utils.clip_grad_norm_(model.parameters(),3)
        opt.step()
        scheduler.step()
        if step==1:
            first=dict(motor=motor.item(),location=location.item(),grad_norm=float(norm),
                       valid_offsets=int(train.valid_np[ids].sum()),link_delta_norm=model.offset_logits.weight.norm().item(),
                       after_sha256=digest_weights(model))
            assert first["link_delta_norm"]>0
            report["first_update"]=first
            print("FIRST_UPDATE",json.dumps(first),flush=True)
        if step%250: continue
        metric=validate(model,val,96)
        metric["step"]=step
        metric["localization"]=localization_metrics(model,val)
        report["validations"].append(metric)
        if metric["score"]<best or step==4000:
            name=f"step-{step:05d}.pt"
            path=args.output/name
            tmp=path.with_suffix(".tmp")
            torch.save(dict(format=report["format"],model={k:v.detach().cpu() for k,v in model.state_dict().items()},
                            step=step,validation_score=metric["score"]),tmp)
            tmp.replace(path)
            digest=sha256(path.read_bytes()).hexdigest()
            if metric["score"]<best:
                best=metric["score"]
                report.update(selected_step=step,selected_file=name,selected_sha256=digest)
            print("CHECKPOINT",json.dumps(dict(step=step,file=name,sha256=digest,score=metric["score"])),flush=True)
    report.update(fit_seconds=time.monotonic()-fit_start,worker_seconds=time.monotonic()-begin,
                  peak_gpu_bytes=torch.cuda.max_memory_allocated())
    (args.output/"report.json").write_text(json.dumps(report,indent=2,allow_nan=False))
    print("DONE",json.dumps({k:report[k] for k in ("selected_step","selected_file","selected_sha256","fit_seconds")}),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    for field in ("original","membership","extra","labels","output"):
        p.add_argument(field,type=Path)
    p.add_argument("--extra-sha",required=True)
    p.add_argument("--labels-sha",required=True)
    run(p.parse_args())
