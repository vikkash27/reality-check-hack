"""Verify the three complete panels, then report target contact, lift and scoring."""
import argparse
from collections import defaultdict
import gzip
import json
from pathlib import Path
from statistics import mean

from .bench import BANKS

ARMS = ("shipping", "rgb", "candidate")


def load(path):
    lines = path.read_text().splitlines()
    metadata = json.loads(next(l[5:] for l in lines if l.startswith("META ")))
    rows = [json.loads(l[4:]) for l in lines if l.startswith("ROW ")]
    return metadata, rows


def tag(row):
    posture = "edge" if row["reset"]["axis_z"] < .7 else "flat"
    return f"{row['size']}_{posture}"


def target(row):
    return "nut" if row["size"] == "stock" else f"m{row['size']}"


def other_contacts(row):
    return sorted(set(row["first_contact"]) - set(row["final"]["goals"]))


def physical(row):
    part = target(row)
    goal = row["final"]["goals"][part]
    return dict(touched=part in row["first_contact"], bilateral=row["bilateral_steps"].get(part, 0) > 0,
                lifted=row["bilateral_lift_mm"].get(part, 0) >= 20,
                placed=goal["met"] and goal["released"] and goal["at_rest"], completed=row["success"],
                nontarget_contact=bool(other_contacts(row)))


def summarize(rows):
    counts = {k: sum(physical(row)[k] for row in rows) for k in physical(rows[0])}
    return dict(n=len(rows), **counts, mean_score=round(mean(r["score"] for r in rows), 3),
                wrong_source=sum(any(s["nearest"] != target(r) for s in r["selected"]) for r in rows),
                decoy_in_seat=sum(not r["decoys_clear"] for r in rows),
                stops=sum(bool(r["stop"]) for r in rows),
                clamps=sum(sum(r["clamps"].values()) for r in rows),
                max_abs_increment=max(r["joint_max"] for r in rows),
                max_in_process_act_s=max(r["in_process_act_s"] for r in rows),
                peaks={k:max(r["safety_peaks"][k] for r in rows) for k in rows[0]["safety_peaks"]})


def compare(input_dir, output):
    output.mkdir(parents=True, exist_ok=False)
    by_arm, meta = {}, {}
    for arm in ARMS:
        meta[arm], rows = load(input_dir / f"fresh-{arm}.log")
        assert meta[arm]["arm"] == arm and meta[arm]["bank"] == "fresh"
        assert [(r["seed"], r["size"]) for r in rows] == BANKS["fresh"]
        by_arm[arm] = rows
    assert len({m["weights"] for m in meta.values()}) == 1
    assert all(m["runtime"] == meta["rgb"]["runtime"] for m in meta.values())
    changes, by_group = [], {a:defaultdict(list) for a in ARMS}
    for i, (seed, size) in enumerate(BANKS["fresh"]):
        trio = {a: by_arm[a][i] for a in ARMS}
        for key in ("initial_state", "initial_images", "reset", "room", "instruction"):
            assert all(r[key] == trio["rgb"][key] for r in trio.values()), (seed, size, key)
        for a, row in trio.items():
            by_group[a][tag(row)].append(row)
            if size == 36:
                prev = by_arm[a][i-1]
                assert prev["seed"] == seed and prev["size"] == 24
                assert row["initial_state"] == prev["initial_state"]
                for k in ("images", "proprio"):
                    assert row["reset"][k] == prev["reset"][k]
                assert row["reset"]["goal"] != prev["reset"]["goal"]
        candidate = trio["candidate"]
        entry = dict(seed=seed, size=size, posture=tag(candidate), room=candidate["room"])
        for control in ("shipping", "rgb"):
            base = trio[control]
            entry[control] = dict(action_parity=candidate["action_hash"] == base["action_hash"],
                                   gained=candidate["success"] and not base["success"],
                                   lost=base["success"] and not candidate["success"],
                                   new_contacts=sorted(set(other_contacts(candidate)) - set(other_contacts(base))))
        changes.append(entry)
    summary = dict(meta=meta, total={a:summarize(rows) for a,rows in by_arm.items()},
                   strata={a:{k:summarize(v) for k,v in gr.items()} for a,gr in by_group.items()},
                   paired=changes)
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    for arm, rows in by_arm.items():
        data = "\n".join(json.dumps(r, separators=(",", ":")) for r in rows) + "\n"
        (output / f"{arm}.jsonl.gz").write_bytes(gzip.compress(data.encode(), mtime=0))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("input_dir", type=Path)
    p.add_argument("output", type=Path)
    compare(**vars(p.parse_args()))
