"""Summarise the edge-nut evidence runs in this folder into summary.json and a printed table."""
import json
from pathlib import Path

HERE = Path(__file__).parent


def row(e):
    rec = e.get("recovery") or {}
    before = e.get("nut_before_recovery") or e["initial"]
    after = e.get("nut_after_recovery")
    end = next((h["step"] for h in e["handover"] if h["event"] in ("nut", "recovery_failed")), None)
    return {"seed": e["seed"], "tilt_before_deg": before["axis_tilt_deg"],
            "tilt_after_deg": None if after is None else after["axis_tilt_deg"],
            "recovery_end_step": end, "attempts": rec.get("attempts"), "recovery_reason": rec.get("reason"),
            "nut_met_step": e["first_nut_met_step"], "score": e["score"], "nut_quality": e["nut_goal"]["quality"],
            "decoy_moved_mm": e["decoy_moved_mm"], "arm_decoy_contact_steps": e["arm_decoy_contact_steps"],
            "decoy_contact_stages": e.get("decoy_contact_stages"), "violations": e["violations"],
            "action_sha256": e["action_sha256"]}


def main():
    runs = {}
    for path in sorted(HERE.glob("*.json")):
        if path.name == "summary.json":
            continue
        d = json.loads(path.read_text())
        rows = [row(e) for e in d["episodes"] if not e.get("skipped")]
        met = [r["nut_met_step"] for r in rows if r["nut_met_step"] is not None]
        runs[path.stem] = {
            "strategy": d["strategy"], "oracle": d["oracle"], "fresh": d["fresh"], "seeds": len(rows),
            "nut_met": len(met), "median_met_step": sorted(met)[len(met) // 2] if met else None,
            "laid_flat_by_recovery": sum(1 for r in rows if r["tilt_after_deg"] is not None and r["tilt_after_deg"] < 15),
            "decoy_touched": sum(1 for r in rows if r["arm_decoy_contact_steps"]),
            "mean_score": round(sum(r["score"] for r in rows) / max(1, len(rows)), 3),
            "rows": rows}
    (HERE / "summary.json").write_text(json.dumps(runs, indent=1) + "\n")
    for name, r in runs.items():
        print(f"{name:24} met {r['nut_met']}/{r['seeds']} median_met {r['median_met_step']} "
              f"flat_by_recovery {r['laid_flat_by_recovery']} decoy_touched {r['decoy_touched']} mean_score {r['mean_score']}")


if __name__ == "__main__":
    main()
