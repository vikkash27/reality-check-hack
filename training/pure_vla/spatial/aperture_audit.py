"""Count eligible post-carry open commands in native labels. Scored physical success is episode-level."""
from collections import Counter,defaultdict
from hashlib import sha256
import io
import json
from pathlib import Path
import sys
import tarfile
import numpy as np
import zstandard

from target_audit import INDEX

CARRY={"lift","test_lift","transfer","carry_out","extract","high"}
MEMBERSHIP="0f53bdbd4b3de72093b4e080e3130662f1177f1e307900215f1cd69e23e9d9fe"


def count(meta,grip):
    calls=meta["calls"]
    frame=np.array([c["frame"] for c in calls])
    phase=[c["phase"].split("/")[-1] for c in calls]
    counts=Counter()
    events=[]
    closed=False
    carried=False
    opened_after_carry=False
    for t,g in enumerate(grip):
        i=int(np.searchsorted(frame,t,side="right")-1)
        represented=0<=t-frame[i]<6
        if g<=.35:
            closed=True
            carried|=phase[i] in CARRY
            opened_after_carry=False
        if g>=.85 and closed:
            counts["first_open_after_close"]+=1
            if carried:
                final=not np.any(grip[t+1:]<=.35)
                kind="final_no_later_close" if final else "intermediate_later_regrasp_command"
                counts[kind]+=1
                counts["post_carry_open_onsets"]+=1
                counts["onsets_covered_by_six_step_label"]+=int(represented)
                counts["onsets_at_observation"]+=int(t==frame[i])
                events.append(dict(frame=t,call_frame=int(frame[i]),phase=phase[i],kind=kind,covered=bool(represented)))
            opened_after_carry=carried
            closed=False
            carried=False
        if opened_after_carry and g>=.85 and represented:
            counts["post_carry_open_rows_in_six_step_labels"]+=1
    counts["parents"]=1
    counts["parents_with_post_carry_open"]=int(bool(events))
    return counts,events


def main(volume,membership_file,output):
    membership=membership_file.read_bytes()
    if sha256(membership).hexdigest()!=MEMBERSHIP:
        raise ValueError("Wrong split")
    keep={r["seed"]:r for r in json.loads(membership)["records"] if r["role"]=="retained"}
    encoded=(volume/f"datasets/scale-public/v1/indexes/{INDEX}.json").read_bytes()
    if sha256(encoded).hexdigest()!=INDEX:
        raise ValueError("Wrong original index")
    summary=defaultdict(Counter)
    records=[]
    for shard in json.loads(encoded)["shards"]:
        wanted={f"{e['seed']}.tar":e for e in shard["episodes"] if e["seed"] in keep}
        if not wanted:
            continue
        blob=(volume/shard["path"]).read_bytes()
        if sha256(blob).hexdigest()!=shard["sha256"]:
            raise ValueError("Wrong shard")
        with zstandard.ZstdDecompressor().stream_reader(io.BytesIO(blob)) as stream,tarfile.open(fileobj=stream,mode="r|") as batch:
            for member in batch:
                if member.name not in wanted:
                    continue
                e=wanted.pop(member.name)
                seed=e["seed"]
                with tarfile.open(fileobj=io.BytesIO(batch.extractfile(member).read()),mode="r:") as episode:
                    raw=episode.extractfile(f"{seed}/episode.json").read()
                    npz=episode.extractfile(f"{seed}/trajectory.npz").read()
                m=json.loads(raw)
                if sha256(npz).hexdigest()!=keep[seed]["trajectory_sha256"] or sha256(raw).hexdigest()!=keep[seed]["episode_sha256"]:
                    raise ValueError("Target receipt mismatch")
                with np.load(io.BytesIO(npz)) as z:
                    stats,events=count(m,z["action"][:,6])
                summary[m["split"]+"/"+m["family"]].update(stats)
                records.append(dict(seed=seed,events=events))
    if len(records)!=209:
        raise ValueError("Expected 201/8 eligible layouts")
    out=dict(definition="first actual aperture >=0.85 after a <=0.35 command and an intervening closed lift/test_lift/transfer/carry_out/extract/high teacher phase",
             membership_sha256=MEMBERSHIP,summary=summary,records=records)
    output.mkdir(parents=True,exist_ok=False)
    (output/"aperture.json").write_text(json.dumps(out,sort_keys=True,indent=2))
    print(json.dumps(summary),flush=True)


if __name__=="__main__":
    main(*map(Path,sys.argv[1:]))
