"""Derive original supervision from the frozen data already on the team volume."""

import argparse
from hashlib import sha256
import io
import json
from pathlib import Path
import tarfile

import numpy as np
from PIL import Image
import zstandard

INDEX = "71cd7d2ebd87ca251868572531126a94360fcae76ddce4dae35bb20819a76077"
VIEWS = ("wrist", "left", "right")


def pixels(encoded):
    with Image.open(io.BytesIO(encoded)) as image:
        image = image.convert("RGB").resize((192,108),Image.Resampling.BILINEAR)
        return np.asarray(image.resize((40,24),Image.Resampling.BILINEAR))


def decode(source, record):
    seed = record["seed"]
    with tarfile.open(fileobj=io.BytesIO(source.read()),mode="r:") as raw:
        def read(name):
            return raw.extractfile(f"{seed}/{name}").read()
        meta=json.loads(read("episode.json"))
        if (any(meta[k]!=v for k,v in record.items()) or meta["protective_stop"] or
                not all(meta[k] for k in ("admitted","replayed","success","decoys_clear"))):
            raise ValueError(f"Unverified episode {seed}")
        trajectory=read("trajectory.npz")
        if sha256(trajectory).hexdigest()!=record["trajectory_sha256"]:
            raise ValueError(f"Changed action journal {seed}")
        with np.load(io.BytesIO(trajectory),allow_pickle=False) as z:
            states,actions,targets=z["state"],z["action"],z["target"]
        if (states.shape!=actions.shape or actions.shape!=(meta["steps"],7) or
                targets.shape!=(len(actions)+1,6) or not np.array_equal(np.diff(targets,axis=0),actions[:,:6])):
            raise ValueError(f"Mismatch in applied increments {seed}")
        if np.abs(actions[:,:6]).max()>.050001 or not 0<=actions[:,6].min()<=actions[:,6].max()<=1:
            raise ValueError(f"Out-of-range actions {seed}")
        goals=[pixels(read(f"goal-{view}.jpg")) for view in VIEWS]
        calls=[c for c in meta["calls"] if c["frame"]+16<=len(actions)]
        result=[]
        for idx in np.linspace(0,len(calls)-1,min(len(calls),36)).round().astype(int):
            call=calls[idx]
            t=call["frame"]
            rgb=[pixels(read(f"{t}-{view}.jpg")) for view in VIEWS]
            row=dict(frame=t,scene_group=meta["scene_group"],instruction=meta["instruction"],seed=seed,
                     sampling_phase=call["phase"],trajectory_sha256=record["trajectory_sha256"])
            result.append((row,np.stack(rgb+goals),states[t].astype("float32"),actions[t:t+6].astype("float32")))
        return result


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--volume",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    args=parser.parse_args()
    content=(args.volume/f"datasets/scale-public/v1/indexes/{INDEX}.json").read_bytes()
    if sha256(content).hexdigest()!=INDEX:
        raise ValueError("Wrong frozen index")
    release=json.loads(content)
    order=release["selected_train_seeds"]
    seen={}
    for k,shard in enumerate(release["shards"],1):
        want={f"{e['seed']}.tar":e for e in shard["episodes"] if e["split"]=="train" and e["seed"] in order}
        if not want:
            continue
        blob=(args.volume/shard["path"]).read_bytes()
        if sha256(blob).hexdigest()!=shard["sha256"]:
            raise ValueError("Wrong shard bytes")
        with zstandard.ZstdDecompressor().stream_reader(io.BytesIO(blob)) as stream:
            with tarfile.open(fileobj=stream,mode="r|") as tar:
                for member in tar:
                    if member.name in want:
                        e=want.pop(member.name)
                        if e["seed"] in seen:
                            raise ValueError("Duplicate parent")
                        seen[e["seed"]]=decode(tar.extractfile(member),e)
        if want:
            raise ValueError("Missing selected episode")
        if k%5==0:
            print("PREPARE",k,len(seen),flush=True)
    if set(seen)!=set(order) or len(seen)!=300:
        raise ValueError("Wrong selected train membership")
    rows,images,states,actions=zip(*(row for seed in order for row in seen[seed]))
    if len(rows)!=10504:
        raise ValueError("Wrong window count")
    args.output.mkdir(parents=True,exist_ok=False)
    file=args.output/"original300.npz"
    np.savez(file,images=np.stack(images),state=np.stack(states),action=np.stack(actions),
             instruction=np.array([r["instruction"] for r in rows]),
             scene_group=np.array([r["scene_group"] for r in rows]),
             frame=np.array([r["frame"] for r in rows]))
    meta=args.output/"original300-rows.json"
    meta.write_text(json.dumps(rows)+"\n")
    manifest=dict(index_sha256=INDEX,partitions=dict(original300=dict(file=file.name,
        sha256=sha256(file.read_bytes()).hexdigest(),row_metadata=meta.name,windows=len(rows),physical_parents=len(seen))))
    (args.output/"manifest.json").write_text(json.dumps(manifest,indent=2)+"\n")
    print("PREPARED",json.dumps(manifest),flush=True)


if __name__=="__main__":
    main()
