"""Fit one pretrained action expert on a fixed non-washer corpus, with parent-level validation."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import time

import numpy as np
import torch
from safetensors.torch import save_file
from training.pretrained_action.smol_base import load_base
from ..spatial.fit import Data, NAMES, SEED
from ..spatial.broader.fit import data_rows, sample_report
from .model import SmolUR

BATCH, STEPS = 16, 1400
BASE_REVISION = "5e8d12a6e2975b0e5e5fce7c8caf47c371d257b6"
PROCESSOR_REVISION = "4cde9d208e19519c36917aa170fffc7e381aa0ad"


def schedule(data):
    rng=np.random.default_rng(SEED)
    # Guarantee an initial pass over every demonstration window. Interleave repeat draws
    # from observed phase/aperture categories to avoid a distribution change mid-fit.
    once=rng.permutation(len(data.group)).tolist()
    rest=STEPS*BATCH-len(once)
    active=[xs for xs in data.index if len(xs)]
    once.extend(int(rng.choice(active[i])) for i in rng.integers(len(active),size=rest))
    return rng.permutation(once).reshape(STEPS,BATCH)


class Examples(Data):
    def __init__(self,rows):
        super().__init__(Path("/"),rows)
        self.instructions=[r["instruction"] for r in rows]

    def prepare(self,model):
        self.tokens,self.token_masks=model.tokens(self.instructions)

    def batch(self,rows):
        ids=torch.as_tensor(rows,device="cuda")
        groups=self.x["group"][ids]
        return (self.x["current"][ids],self.goal[groups],self.tokens[groups],self.token_masks[groups],
                self.x["state"][ids]), self.x["actions"][ids], self.x["mask"][ids]


@torch.inference_mode()
def validation(model,data):
    # Deterministic physical-unit commands using the exact runtime denoiser.
    results=[]
    for start in range(0,len(data.group),BATCH):
        inputs,true,mask=data.batch(np.arange(start,min(start+BATCH,len(data.group))))
        pred=model.sample(*inputs)
        counts=mask.sum(1)
        joint=((pred[:,:,:6]-true[:,:,:6]).abs().mean(-1)*mask).sum(1)/counts
        aperture=((pred[:,:,6]-true[:,:,6]).abs()*mask).sum(1)/counts
        score=joint/.05+aperture
        results.append(torch.stack([score,joint,aperture],dim=1).cpu().numpy())
    obs=np.concatenate(results)
    parents=[float(obs[data.group==i,0].mean()) for i in range(len(data.parents))]
    phases={k:float(obs[idx,0].mean()) for k,idx in zip(NAMES,data.index) if len(idx)}
    return dict(score=float((np.mean(parents)+np.mean(list(phases.values())))/2),parent_mean=float(np.mean(parents)),
                phase_scores=phases,joint_mae_rad=float(obs[:,1].mean()),aperture_mae=float(obs[:,2].mean()))


def changed_groups(params):
    groups={"expert_last_four":[],"vision_connector":[],"state_projection":[],"motor_projections":[]}
    for n,p in params.items():
        key=("expert_last_four" if "lm_expert" in n else "vision_connector" if "connector" in n
             else "state_projection" if "state_proj" in n else "motor_projections")
        groups[key].append((n,p))
    return groups


def write_checkpoint(output,step,trainable,model,metric,load_source):
    folder=output/f"step-{step:05d}"
    folder.mkdir()
    payload=folder/"tuned.safetensors"
    save_file({n:p.detach().cpu().contiguous() for n,p in trainable.items()},str(payload))
    digest=sha256(payload.read_bytes()).hexdigest()
    meta=dict(format="smolvla-ur-v1",base="lerobot/smolvla_base",base_revision=BASE_REVISION,
              processor_revision=PROCESSOR_REVISION,strict_loader_sha256=load_source,
              file=payload.name,sha256=digest,state_mean=model.state_mean.tolist(),state_std=model.state_std.tolist(),
              command="6 commanded-target increments in radians and one absolute opening; six rows",
              image_size=model.image_size,denoising_steps=model.core.config.num_steps,initial_noise_seed=63171,
              step=step,selection_score=metric["score"])
    (folder/"adapter.json").write_text(json.dumps(meta,indent=2)+"\n")
    return folder.name,digest


def main(args):
    start=time.monotonic()
    import training.pretrained_action.smol_base as loader
    loader_sha=sha256(Path(loader.__file__).read_bytes()).hexdigest()
    torch.manual_seed(SEED)
    torch.set_float32_matmul_precision("high")
    train_rows,val_rows=data_rows(args.original,args.membership,args.extra,args.extra_sha)
    train,val=Examples(train_rows),Examples(val_rows)
    q=train.x["state"]
    model=SmolUR(load_base(args.base,"cuda"), q.mean(0),q.std(0).clamp_min(.04),"cuda")
    params=model.configure_trainable()
    groups=changed_groups(params)
    train.prepare(model)
    val.prepare(model)
    plan=schedule(train)
    counts=sample_report(train,train_rows,plan)
    counts["definition"]="One full permutation of all windows plus equal-probability phase-category draws, globally shuffled."
    report=dict(format="smolvla-ur-v1",gpu=torch.cuda.get_device_name(),torch=str(torch.__version__),
                precision="BF16 CUDA autocast with mixed parameter storage",
                trainable_dtype_elements={str(dtype):sum(p.numel() for p in params.values() if p.dtype==dtype)
                                          for dtype in {p.dtype for p in params.values()}},steps=STEPS,batch=BATCH,
                train=train.summary(),validation=val.summary(),physical_train_parents=len(set(train.parents)),
                physical_validation_parents=len(set(val.parents)),train_tracks=len(train.parents),
                state_mean=model.state_mean.tolist(),state_std=model.state_std.tolist(),camera_size=model.image_size,
                base_revision=BASE_REVISION,processor_revision=PROCESSOR_REVISION,loader_sha256=loader_sha,
                input_action_dim=model.core.config.max_action_dim,output_command_dim=7,
                trainable=sum(p.numel() for p in params.values()),total=sum(p.numel() for p in model.parameters()),
                image_projected_grid=[6,6],valid_action_rows=train.valid_rows,
                actual_opening_windows=len(train.index[NAMES.index("opening")]),
                actual_closing_windows=len(train.index[NAMES.index("closing")]),
                trainable_groups={k:sum(p.numel() for n,p in l) for k,l in groups.items()},
                parameter_names=list(params),sample_report=counts,sampler_sha256=sha256(plan.astype("<i4").tobytes()).hexdigest(),
                validations=[],optimizer="AdamW; LR 4e-5, weight decay .01, 50-step linear warmup and cosine decay to 0.25x")
    setup={k:v for k,v in report.items() if k not in ("parameter_names","sample_report","validations")}
    args.output.mkdir(parents=True,exist_ok=False)
    print("SETUP",json.dumps(setup),flush=True)
    opt=torch.optim.AdamW(params.values(),lr=.00004,weight_decay=.01,fused=True)
    def factor(step):
        return (step+1)/50 if step<50 else .25+.75*(1+np.cos(np.pi*(step-50)/(STEPS-50)))/2
    scheduler=torch.optim.lr_scheduler.LambdaLR(opt,factor)
    best=float("inf")
    seen=set()
    witnesses={k:(next((n,p) for n,p in entries if p.ndim==2)) for k,entries in groups.items()}
    initial={k:p.detach().clone() for k,(n,p) in witnesses.items()}
    start_fit=time.monotonic()
    for step,rows in enumerate(plan,1):
        seen.update(rows.tolist())
        inputs,actions,mask=train.batch(rows)
        opt.zero_grad(set_to_none=True)
        loss=model.flow_loss(*inputs,actions,mask)
        loss.backward()
        grad=float(torch.nn.utils.clip_grad_norm_(params.values(),2))
        if not np.isfinite(grad) or not torch.isfinite(loss):
            raise ValueError("Nonfinite gradient or loss")
        if step==1:
            grad7=model.core.action_out_proj.weight.grad[6].float().norm().item()
            per_group={k:sum(float(p.grad.float().square().sum()) for _,p in entries if p.grad is not None)**.5 for k,entries in groups.items()}
        opt.step()
        scheduler.step()
        if step==1:
            changes={k:dict(name=n,max_abs_delta=float((p.detach()-initial[k]).abs().max())) for k,(n,p) in witnesses.items()}
            first=dict(step=1,loss=loss.item(),gradient=grad,seventh_output_gradient=grad7,
                       group_gradient=per_group,changes=changes,batch_valid_rows=int(mask.sum()))
            if min(grad7,*per_group.values())<=0 or any(v["max_abs_delta"]<=0 for v in changes.values()):
                raise ValueError(f"Inactive required pretrained block or opening coordinate: {first}")
            report["first_update"]=first
            print("FIRST_UPDATE",json.dumps(first),flush=True)
            del initial
        if step==1 or step%50==0:
            print("PROGRESS",step,float(loss.detach()),len(seen),round(time.monotonic()-start_fit,2),flush=True)
        if step not in (100,350,700,1050,1400): continue
        metric=validation(model,val)
        metric.update(step=step,train_loss=float(loss.detach()),seen_windows=len(seen),fit_seconds=time.monotonic()-start_fit)
        if metric["score"]<best or step==STEPS:
            name,digest=write_checkpoint(args.output,step,params,model,metric,loader_sha)
            metric.update(folder=name,sha256=digest)
            if metric["score"]<best:
                best=metric["score"]
                report.update(selected_folder=name,selected_sha256=digest,selected_step=step)
        report["validations"].append(metric)
        (args.output/"progress.json").write_text(json.dumps(report,indent=2))
        print("VALIDATION",json.dumps(metric),flush=True)
    report.update(fit_seconds=time.monotonic()-start_fit,worker_seconds=time.monotonic()-start,
                  examples_per_second=STEPS*BATCH/(time.monotonic()-start_fit),seen_windows=len(seen),
                  peak_gpu_bytes=torch.cuda.max_memory_allocated())
    (args.output/"report.json").write_text(json.dumps(report,indent=2))
    print("DONE",json.dumps({k:report[k] for k in ("selected_folder","selected_sha256","fit_seconds","seen_windows")}),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    for key in ("original","membership","extra","base","output"):
        p.add_argument(key,type=Path)
    p.add_argument("--extra-sha",required=True)
    main(p.parse_args())
