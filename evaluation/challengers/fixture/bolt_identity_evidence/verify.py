"""Validate all three paired native panels without launching the simulator."""
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
SEEDS = (0, 1, 2, 3, *range(64, 72))


def read(name):
    return json.loads((HERE / name).read_text())


def main():
    reports = [read(name) for name in ("frozen.json", "clearance-only.json", "identity.json")]
    frozen = reports[0]
    expected_sources = frozen["sources"]
    assert expected_sources == frozen["baseline_sources"]
    source_hash = hashlib.sha256((HERE.parent / "bolt_identity.py").read_bytes()).hexdigest()
    assert reports[-1]["sources"]["fixture/bolt_identity.py"] == source_hash
    indexes = []
    for report in reports:
        assert report["engine"] == frozen["engine"]
        assert report["baseline_sources"] == expected_sources
        before, after = expected_sources, report["sources"]
        changes = {k for k in before.keys() | after.keys() if before.get(k) != after.get(k)}
        assert changes == (set() if report is frozen else {"fixture/bolt_identity.py", "fixture/policy.py"})
        index = {row["seed"]: row for row in report["episodes"]}
        assert len(report["episodes"]) == len(index) == 12 and set(index) == set(SEEDS)
        indexes.append(index)
    archived = []
    for name in ("full-v3-requested.json","full-v3-fresh.json"):
        archived.extend(json.loads((HERE.parent / "evidence" / name).read_text())["episodes"])
    for r in archived:
        assert indexes[0][r["seed"]]["action_sha256"] == r["action_sha256"]
    for seed in SEEDS:
        a, b, c = (ix[seed] for ix in indexes)
        assert a["initial_state_hash"] == b["initial_state_hash"] == c["initial_state_hash"]
        assert c["steps"] <= 1200 and (c["steps"] == 1200 or c["success"])
        if not c["identity_log"]:
            assert a["action_sha256"] == b["action_sha256"] == c["action_sha256"]
    assert "decoy large_bolt in bore_m16" in indexes[0][3]["final"]["violations"]
    assert indexes[2][3]["success"] and not indexes[2][3]["final"]["violations"]
    print("Verified 36 scored episodes on 12 matched public starts and all original baseline action hashes.")


if __name__ == "__main__":
    main()
