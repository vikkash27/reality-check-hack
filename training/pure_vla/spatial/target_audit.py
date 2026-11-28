"""Classify by the sole allowed actual goal tuples; verify held-out washer identities."""
from collections import Counter
from hashlib import sha256
import io
import json
from pathlib import Path
import sys
import tarfile
import zstandard

INDEX="71cd7d2ebd87ca251868572531126a94360fcae76ddce4dae35bb20819a76077"
PREPARED="528c0871ee0c46c8b07b7c19a4c8cace60db78b531027498bc8de134ff4bc14c"
TARGETS={
    (("bolt","tray","",""),):"bolt",
    (("washer","tray","",""),):"washer",
    (("small_bolt","bore_m16","",""),("nut","hex_m30","","")):"fixture",
}


def canonical(rows):
    return json.dumps(rows,sort_keys=True,separators=(",",":"),ensure_ascii=True).encode()


def main(volume, prepared_file, output):
    packed=(volume/f"datasets/scale-public/v1/indexes/{INDEX}.json").read_bytes()
    prepared=prepared_file.read_bytes()
    if sha256(packed).hexdigest()!=INDEX or sha256(prepared).hexdigest()!=PREPARED:
        raise ValueError("Input identity changed")
    expected={r["seed"]:r for r in json.loads(prepared)["records"]}
    rows=[]
    for shard in json.loads(packed)["shards"]:
        wanted={f"{e['seed']}.tar":e for e in shard["episodes"] if e["seed"] in expected}
        if not wanted:
            continue
        blob=(volume/shard["path"]).read_bytes()
        if sha256(blob).hexdigest()!=shard["sha256"]:
            raise ValueError("Wrong source shard")
        with zstandard.ZstdDecompressor().stream_reader(io.BytesIO(blob)) as stream:
            with tarfile.open(fileobj=stream,mode="r|") as batch:
                for member in batch:
                    if member.name not in wanted:
                        continue
                    episode=wanted.pop(member.name)
                    seed=episode["seed"]
                    with tarfile.open(fileobj=io.BytesIO(batch.extractfile(member).read()),mode="r:") as tar:
                        raw=tar.extractfile(f"{seed}/episode.json").read()
                        meta=json.loads(raw)
                        trajectory=tar.extractfile(f"{seed}/trajectory.npz").read()
                    if any(meta[k]!=v for k,v in episode.items()) or sha256(trajectory).hexdigest()!=episode["trajectory_sha256"]:
                        raise ValueError("Changed source identity")
                    goal=tuple(tuple(g[k] for k in ("part","seat","on","pose")) for g in meta["scene"]["goals"])
                    family=TARGETS[goal]
                    if family!=meta["family"] or meta["scene_group"]!=expected[seed]["scene_group"] or not all(meta["goals_released"]):
                        raise ValueError("Unexpected target or family")
                    role="excluded_washer" if family=="washer" else "retained"
                    rows.append(dict(seed=seed,role=role,split=meta["split"],family=family,goals=goal,
                                     scene_group=meta["scene_group"],initial_hash=meta["initial_hash"],
                                     trajectory_sha256=episode["trajectory_sha256"],episode_sha256=sha256(raw).hexdigest(),
                                     archive_sha256=shard["sha256"],prepared_sha256=expected[seed]["sha256"]))
        if wanted:
            raise ValueError("Missing declared source episode")
    rows.sort(key=lambda r:r["seed"])
    if len(rows)!=312 or len({r["scene_group"] for r in rows})!=312 or len({r["initial_hash"] for r in rows})!=312:
        raise ValueError("Repeated or missing physical layout")
    partitions={}
    for role in ("retained","excluded_washer"):
        for phase in ("train","validation"):
            group=[r for r in rows if r["role"]==role and r["split"]==phase]
            partitions[role+"_"+phase]=dict(count=len(group),seeds=[r["seed"] for r in group],
                                            sha256=sha256(canonical(group)).hexdigest())
    if [v["count"] for v in partitions.values()]!=[201,8,99,4]:
        raise ValueError("Expected 201/8 retained and 99/4 excluded")
    receipt=dict(index_sha256=INDEX,prepared_sha256=PREPARED,partitions=partitions,records=rows)
    output.mkdir(parents=True,exist_ok=False)
    encoded=canonical(receipt)
    (output/"membership.json").write_bytes(encoded)
    print(json.dumps(dict(membership_sha256=sha256(encoded).hexdigest(),
                     partitions={k:dict(count=v["count"],sha256=v["sha256"]) for k,v in partitions.items()})),flush=True)


if __name__=="__main__":
    main(*map(Path,sys.argv[1:]))
