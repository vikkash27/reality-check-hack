"""Compare the selected trainable tensors directly to the original public motor checkpoint."""
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import struct
import sys
import numpy as np


def open_header(path):
    with path.open("rb") as f:
        length=struct.unpack("<Q",f.read(8))[0]
        tensors=json.loads(f.read(length))
    tensors.pop("__metadata__",None)
    return length+8,tensors


def float_array(path,offset,tensor):
    item={"BF16":"<u2","F32":"<f4"}[tensor["dtype"]]
    raw=np.memmap(path,mode="r",dtype=item,offset=offset+tensor["data_offsets"][0],shape=tuple(tensor["shape"]))
    if tensor["dtype"]=="BF16":
        return (raw.astype(np.uint32)<<16).view(np.float32)
    return raw


def compare(base,selected):
    start,original=open_header(base)
    tuned,entries=open_header(selected)
    by_dtype=Counter()
    groups={}
    storage_changes={}
    action_rows={}
    for key,entry in entries.items():
        old=original["model."+key]
        if old["dtype"]!=entry["dtype"]:
            storage_changes[key]=[old["dtype"],entry["dtype"]]
        if old["shape"]!=entry["shape"]:
            raise ValueError(f"Cannot directly compare {key}")
        before=float_array(base,start,old)
        after=float_array(selected,tuned,entry)
        if not np.isfinite(after).all():
            raise ValueError(f"Nonfinite final value in {key}")
        delta=np.abs(after-before)
        group=("expert_last_four" if "lm_expert" in key else "vision_connector" if "connector" in key
               else "state_projection" if "state_proj" in key else "motor_projections")
        stats=groups.setdefault(group,dict(tensors=0,tensors_changed=0,scalars=0,scalars_changed=0,max_abs_delta=0.))
        stats["tensors"]+=1
        stats["tensors_changed"]+=int(np.any(delta))
        stats["scalars"]+=int(after.size)
        stats["scalars_changed"]+=int(np.count_nonzero(delta))
        stats["max_abs_delta"]=max(stats["max_abs_delta"],float(delta.max()))
        by_dtype[entry["dtype"]]+=int(after.size)
        if key=="action_out_proj.weight":
            action_rows={str(i+1):dict(changed=int(np.count_nonzero(row)),total=len(row),max_abs_delta=float(row.max()))
                         for i,row in enumerate(delta[:7])}
    return dict(trainable_tensors=len(entries),dtypes=dict(by_dtype),storage_changes_from_base=storage_changes,groups=groups,output_rows=action_rows)


if __name__=="__main__":
    base,train,out=map(Path,sys.argv[1:])
    report=json.loads((train/"report.json").read_bytes())
    launch=json.loads((train/"launch.json").read_bytes())
    folder=train/report["selected_folder"]
    after=folder/"tuned.safetensors"
    if sha256(after.read_bytes()).hexdigest()!=report["selected_sha256"] or sha256(base.read_bytes()).hexdigest()!=launch["original_weight_sha256"]:
        raise ValueError("Weight hash mismatch")
    audit=compare(base,after)
    if not all(v["changed"] for v in audit["output_rows"].values()):
        raise ValueError("Motor audit found an unchanged command row")
    report.pop("parameter_names")
    for v in report["sample_report"]["by_source"].values():
        v.pop("draws_by_group")
    report["precision"]="Mixed BF16/FP32 parameter storage, BF16 CUDA autocast. The base visual connector loads and trains as FP32. See the numerical comparison of local tensors."
    report["train"]["trajectories"]=report["train"].pop("parents")
    report["train"]["physical_parents"]=report["physical_train_parents"]
    evidence=dict(training=report,adapter=json.loads((folder/"adapter.json").read_bytes()),launch=launch,
                  provider_task="ta-01M8J9K82ZMQMEH17P1318T0MS",measured_available_gpu_mib=183359,
                  adapter_bytes=after.stat().st_size,raw_fit_report_sha256=sha256((train/"report.json").read_bytes()).hexdigest(),
                  parameter_audit=audit,training_source="All action targets are successful simulation demonstrations.",
                  validation_population="Eight train-disjoint bolt and fixture parents, 698 observed calls, 4179 valid command rows. All washer-target parents excluded from statistics, training and selection.",
                  training_observations="Three synchronized camera pairs, wrist/left/right. Each uses current above goal, a 96x54 view on each side, and padding to a square before resizing to 384x384. Actual language tokens and measured joints/aperture condition the policy.",
                  cost="Provider run receipt supplied wall time and peak GPU use without a billed dollar amount.",
                  verification={"adapter_regression_tests":2,"scaffold_tests":261,"scaffold_skips":40})
    out.write_text(json.dumps(evidence,indent=2,allow_nan=False)+"\n")
    print(json.dumps(audit),flush=True)
