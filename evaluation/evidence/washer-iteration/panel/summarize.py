"""Summarize immutable native traces. Optionally verify all matched starts against a control."""
from collections import Counter
from hashlib import sha256
import json
import os
from pathlib import Path
from statistics import mean


SUITE = Path(os.environ.get("RC_PANEL_SUITE", Path(__file__).resolve().parents[4]/".local/washer-iteration/panel/suite.json"))


def summarize(folder, control=None):
    suite = json.loads(SUITE.read_text())
    pin = json.loads((folder/"pin.json").read_text())
    if sha256(SUITE.read_bytes()).hexdigest()!=pin["suite_sha256"]:
        raise ValueError("Frozen suite differs")
    groups = {}
    receipts = []
    for case in suite["cases"]:
        p = folder/case["id"]/"summary.json"
        if not p.is_file():
            continue
        data = json.loads(p.read_text())
        if data["case"]!=case or data["identity"]!=pin["identity"]:
            raise ValueError(f"Case or policy mismatch at {p}")
        if control is not None:
            ref = json.loads((control/case["id"]/"summary.json").read_text())
            for name in ("initial_state_sha256","initial_wire_sha256","initial_cameras","instruction"):
                if ref[name]!=data[name]:
                    raise ValueError(f"Unmatched start at {case['id']}: {name}")
        if not (p.parent/data["replay"]).is_file() or not (p.parent/data["trace"]).is_file():
            raise ValueError(f"Missing evidence for {case['id']}")
        groups.setdefault(case["family"],[]).append(data)
        receipts.append(dict(id=case["id"],summary_sha256=sha256(p.read_bytes()).hexdigest(),
            trace_sha256=sha256((p.parent/data["trace"]).read_bytes()).hexdigest(),
            replay_sha256=sha256((p.parent/data["replay"]).read_bytes()).hexdigest()))
    families = {}
    for f,rs in groups.items():
        families[f]=dict(n=len(rs),weight=rs[0]["case"]["weight"],settled=sum(r["settled_complete"] for r in rs),
            target_contact=sum(bool(r["first_requested_contacts"]) for r in rs),
            target_contact_and_20mm_lift=sum(any(name in r["first_requested_contacts"] and lift>=20
                for name,lift in r["max_lift_mm"].items()) for r in rs),
            max_target_lift_mm=max(max(r["max_lift_mm"].values()) for r in rs),
            wrong_contact=sum(bool(r["wrong_contacts"]) for r in rs),decoy_violation=sum(bool(r["any_decoy_violations"]) for r in rs),
            stops=dict(Counter(r["stop"]["limit"] for r in rs if r["stop"])),score=mean(r["score"] for r in rs),
            max_safety={k:max(r["safety"][k]["value"] for r in rs) for k in rs[0]["safety"]},
            max_act_s=max(r["act_s"] for r in rs),max_wall_s=max(r["wall_s"] for r in rs),
            limits=dict(sum((Counter(r["action_limits"]) for r in rs),Counter())),
            holds=dict(sum((Counter(r["holds"]) for r in rs),Counter())))
    complete=len(receipts)==len(suite["cases"])
    weighted=sum(g["weight"]*g["score"] for g in families.values()) / 8 if complete else None
    return dict(identity=pin["identity"],suite_sha256=pin["suite_sha256"],complete=complete,
        matched_control=control.name if control is not None else None,families=families,weighted_score=weighted,
        returns=receipts)


if __name__=="__main__":
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument("folder",type=Path)
    parser.add_argument("--control",type=Path)
    parser.add_argument("--output",type=Path)
    args=parser.parse_args()
    out=args.output or args.folder/"aggregate.json"
    out.write_text(json.dumps(summarize(args.folder,args.control),indent=2)+"\n")
