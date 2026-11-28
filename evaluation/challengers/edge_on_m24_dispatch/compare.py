"""Validate exact case counts and paired physics before reporting any totals."""
import argparse
from collections import Counter, defaultdict
import gzip
import json
from pathlib import Path
from statistics import mean

from .bench import BANKS, PUBLIC
from .export import TREES

ARMS = ("shipping", "previous", "candidate")


def compact(path, records):
    with gzip.open(path, "wt") as out:
        for row in records:
            out.write(json.dumps(row, separators=(",", ":"), allow_nan=False) + "\n")


def read_arm(paths):
    meta = None
    rows = {}
    for path in paths:
        for line in path.read_text().splitlines():
            if line.startswith("META "):
                info = json.loads(line[5:])
                assert meta is None or meta == info
                meta = info
            elif line.startswith("ROW "):
                row = json.loads(line[4:])
                key = row["seed"], row["variant"]
                assert key not in rows
                rows[key] = row
            else:
                raise ValueError(f"Unexpected line in {path}: {line[:120]}")
    return meta, rows


def stratum(row):
    size = row["variant"]
    if isinstance(size, int):
        posture = "flat" if row["reset"]["pose"][f"m{size}"] > .7 else "edge"
        return f"M{size} {posture}"
    if size == PUBLIC:
        return "stock fixture"
    return "stock washer tray" if "washer" in row["instruction"].lower() else "stock bolt tray"


def compare(root, out):
    out.mkdir(parents=True, exist_ok=False)
    results = {}
    for bank, keys in BANKS.items():
        by_arm = {}
        metadata = {}
        for arm in ARMS:
            paths = ([root/f"known-{arm}.log"] if bank == "known"
                     else sorted((root/"fresh").glob(f"{arm}-*.log")))
            meta, rows = read_arm(paths)
            assert meta["source"] == TREES[arm]
            assert meta["arm"] == arm and meta["bank"] == bank and set(keys) == set(rows)
            by_arm[arm], metadata[arm] = rows, meta
            compact(out/f"{bank}-{arm}.jsonl.gz", (rows[k] for k in keys))
        grouped = defaultdict(list)
        fails = []
        for k in keys:
            s, p, c = (by_arm[arm][k] for arm in ARMS)
            for field in ("initial_state","initial_images","instruction","reset"):
                assert s[field] == p[field] == c[field], (field, k)
            assert all(metadata["shipping"][f] == metadata["candidate"][f] == metadata["previous"][f]
                       for f in ("runtime", "weights","opencv"))
            kind = stratum(c)
            if c["variant"] == 36 and (k[0],24) in by_arm["candidate"]:
                sibling = by_arm["candidate"][k[0],24]
                assert c["initial_state"] == sibling["initial_state"]
                assert c["reset"]["images"] == sibling["reset"]["images"]
                assert c["reset"]["proprio"] == sibling["reset"]["proprio"]
                assert c["reset"]["goal"] != sibling["reset"]["goal"]
            dispatch = c["gate"] == "confirmed_edge"
            false = dispatch and (kind != "M24 edge" or len(c["selected"]) != 1
                                  or c["selected"][0]["nearest"] != "m24")
            match = by_arm["previous" if dispatch else "shipping"][k]
            for field in ("action_hash","applied_sha256","steps","stages","finished","final","score"):
                if match[field] != c[field]:
                    fails.append((k,field))
            item = dict(case=k, room=c["room"], dispatch=dispatch, false=false,
                        matched=match["applied_sha256"]==c["applied_sha256"], gate=c["gate"])
            grouped[kind].append(item)
            grouped["all"].append(item)
        def stats(items):
            ans = dict(n=len(items), dispatch=sum(v['dispatch'] for v in items),
                       gates=dict(Counter(v['gate'] for v in items)), matches=sum(v['matched'] for v in items),
                       false_dispatch=[v['case'] for v in items if v['false']],
                       rooms=dict(Counter(v['room'] for v in items)))
            for arm in ARMS:
                records = [by_arm[arm][v["case"]] for v in items]
                ans[arm] = dict(success=sum(r["success"] for r in records),
                    score=round(mean(r["score"] for r in records),3),
                    placed=dict(Counter(part for r in records for part in r["placed"])),
                    decoy_contacts=[[r["seed"],r["variant"],r["decoy_contacts"]] for r in records if r['decoy_contacts']],
                    stops=[[r["seed"],r["variant"],r["stop"]] for r in records if r['stop']],
                    peak_force=max(r['safety_peaks']['tcp_force_n'] for r in records),
                    clamped_steps=sum(sum(r['clamps'].values()) for r in records),
                    worst_inprocess_s=max(r['in_process_act_s'] for r in records))
            for control in ARMS[:2]:
                for wins in (True,False):
                    ans[("wins_" if wins else "losses_")+control] = [v["case"] for v in items
                        if by_arm["candidate"][v["case"]]["success"] == wins
                        and by_arm[control][v["case"]]["success"] != wins]
            return ans
        results[bank] = dict(meta=metadata, discrepancies=fails, strata={k:stats(v) for k,v in grouped.items()})
        if bank == "fresh":
            probes = {}
            for arm in ("shipping","previous"):
                probe = [json.loads(line) for line in (root/f"reset-{arm}.log").read_text().splitlines()]
                assert len(probe) == 80 and {q["seed"] for q in probe} == set(range(98178000,98178080))
                for q in probe:
                    assert q["images"] == by_arm[arm][q["seed"],24]["reset"]["images"]
                probes[arm] = {q["seed"]:q for q in probe}
            diagnosis = []
            for v in grouped["M24 edge"]:
                seed = v["case"][0]
                s,p = (probes[arm][seed] for arm in ("shipping","previous"))
                candidate = by_arm["candidate"][seed,24]
                stages = [stage.split("/")[-1] for _,stage in candidate["stages"]]
                diagnosis.append(dict(seed=seed, room=v["room"], gate=v["gate"],
                    touched="m24" in candidate["first_contact"], sweep="push_across" in stages,
                    reobserve="reobserve" in stages, lifted_mm=candidate["bilateral_lift_mm"].get("m24",0.),
                    candidate_failure=candidate["reason"] or [item["reason"] for item in candidate["finished"] if not item["done"]],
                    first_packet_diff=s["reset_response"]!=p["reset_response"],
                    shipping_initial_motion=s["moves"], shipping_stage=s["stage"], previous_stage=p["stage"],
                    previous_placed=by_arm["previous"][seed,24]["success"],
                    candidate_placed=by_arm["candidate"][seed,24]["success"],
                    shipping_first=s["reset_response"], previous_first=p["reset_response"]))
            results[bank]["edge_decisions"] = diagnosis
    (out/"paired.json").write_text(json.dumps(results, indent=2, allow_nan=False)+"\n")
    return results


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("root",type=Path)
    cli.add_argument("out",type=Path)
    compare(**vars(cli.parse_args()))
