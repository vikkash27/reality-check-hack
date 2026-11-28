"""Read exactly the frozen successful 300-parent training membership."""
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import numpy as np

INDEX_SHA="71cd7d2ebd87ca251868572531126a94360fcae76ddce4dae35bb20819a76077"
PACK="60b22acaa2deda6b93b18d8af04e178f62a7c561"
CONTEXTS=("bolt-tray","washer-tray","fixture-bolt-first","fixture-nut-first","nut-tray","nut-pocket")


def context(instruction):
    text=instruction.lower()
    bolt,washer,nut=(word in text for word in ("bolt","washer","nut"))
    if bolt and nut and not washer and "hole" in text and "pocket" in text:
        return "fixture-bolt-first" if text.find("bolt")<text.find("nut") else "fixture-nut-first"
    if sum((bolt,washer,nut))!=1:return None
    if washer and "tray" in text:return "washer-tray"
    if bolt and "tray" in text:return "bolt-tray"
    if nut and "tray" in text:return "nut-tray"
    if nut and "pocket" in text:return "nut-pocket"
    return None


def features(images,state,frame,contexts):
    x=np.asarray(images,dtype=np.float32)/127.5-1
    n=len(x)
    x=x.reshape(n,6,6,4,10,4,3).mean((3,5))
    x=np.concatenate((x[:,:3],x[:,3:]-x[:,:3]),axis=1).reshape(n,-1)
    state=np.asarray(state,np.float32)
    progress=np.asarray(frame,np.float32).reshape(-1,1)/600
    c=np.eye(len(CONTEXTS),dtype=np.float32)[np.asarray(contexts)]
    return np.concatenate((state,np.sin(state[:,:6]),np.cos(state[:,:6]),progress,np.tanh(progress),c,x),axis=1)


def load(index_path,cache,ledger):
    blob=Path(index_path).read_bytes()
    if sha256(blob).hexdigest()!=INDEX_SHA:raise ValueError("Frozen fit membership mismatch")
    index=json.loads(blob)
    if index["pack"]!=PACK:raise ValueError("Pack mismatch")
    seeds=index["selected_train_seeds"]
    if len(seeds)!=300 or len(set(seeds))!=300:raise ValueError("Expected 300 distinct parents")
    entries={e["seed"]:(e,s["sha256"]) for s in index["shards"] for e in s["episodes"]}
    xs,ys,parents,receipts=[],[],[],[]
    counts=Counter()
    for seed in seeds:
        entry,shard=entries[seed]
        ep=json.loads((Path(ledger)/f"{seed}.json").read_text())
        if entry["split"]!="train" or not all(ep[k] for k in ("success","admitted","replayed","decoys_clear")) or ep["protective_stop"]:
            raise ValueError(f"Invalid successful training parent {seed}")
        if any(ep[k]!=value for k,value in entry.items()):raise ValueError("Selected episode identity changed")
        path=Path(cache)/f"{seed}.npz"
        with np.load(path,allow_pickle=False) as z:
            cached_shard=str(z["shard"])
            receipt=json.loads((Path(cache)/f"{cached_shard}.json").read_text())
            if not any(r==entry for r in receipt):raise ValueError("Cache source episode differs from final membership")
            im,state,action,frame=z["images"],z["state"],z["action"],z["frame"]
            if str(z["family"])!=entry["family"]:raise ValueError("Cache source changed")
            n=len(frame)
            if im.shape!=(n,6,24,40,3) or state.shape!=(n,7) or action.shape!=(n,6,7):raise ValueError("Cache shape mismatch")
            if np.any(frame<0) or np.any(frame+6>entry["steps"]):raise ValueError("Window beyond episode")
            if len({int(t)+j for t in frame for j in range(6)})!=n*6:raise ValueError("Overlapping supervised action rows")
            if not np.isfinite(state).all() or not np.isfinite(action).all() or np.max(abs(action[:,:,:6]))>.050001 or np.any((action[:,:,6]<0)|(action[:,:,6]>1)):
                raise ValueError("Bad action units or scale")
            task=context(ep["instruction"])
            if task not in CONTEXTS:raise ValueError(f"Unrecognised original context {seed}")
            xs.append(features(im,state,frame,np.full(n,CONTEXTS.index(task))))
            ys.append(action.copy())
            parents.extend([seed]*n)
            counts[entry["family"]]+=1
            receipts.append(dict(seed=seed,family=entry["family"],context=task,windows=n,action_rows=n*6,
                episode_steps=entry["steps"],cache_sha256=sha256(path.read_bytes()).hexdigest(),
                trajectory_sha256=entry["trajectory_sha256"],shard_sha256=shard,cached_shard_sha256=cached_shard,
                instruction=ep["instruction"]))
    if dict(counts)!={"bolt":101,"washer":99,"fixture":100}:raise ValueError(f"Family counts differ {counts}")
    return np.concatenate(xs),np.concatenate(ys),np.asarray(parents),receipts
