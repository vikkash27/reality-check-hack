"""Verify the frozen episode receipts and compute the four-case score table."""

import json
from hashlib import sha256
from pathlib import Path
from statistics import mean

EVIDENCE = Path(__file__).with_name("evidence")
CASES = {25161000, 25161001, 25161016, 25161017}


def read(name):
    return [json.loads(row) for row in (EVIDENCE / name).read_text().splitlines()]


def verify():
    rows = read("episodes.jsonl")
    native_file = EVIDENCE / "native-flux.jsonl"
    assert (
        sha256(native_file.read_bytes()).hexdigest()
        == "b58576d7747e134576f5814474e2ebaeb55c0b01b170e5e263a8432720acc6d3"
    )
    native = read(native_file.name)
    fit = json.loads((EVIDENCE / "export.json").read_bytes())
    assert len(set(fit["parents"])) == 100 and len(set(fit["validation"])) == 6
    assert not set(fit["parents"]).intersection(fit["validation"])
    assert not CASES.intersection(fit["parents"] + fit["validation"])
    assert fit["updates"] == 160 and fit["reload_max_abs"] == 0.0
    assert (EVIDENCE / "gpu-selftest.txt").read_text().strip().endswith("ALL PASS")
    assert len(native) == 4 and len(rows) == 24
    for n in native:
        matched = [r for r in rows if r["seed"] == n["seed"]]
        assert len(matched) == 6 and len({r["arm"] for r in matched}) == 6
        assert all(
            r["initial_hash"] == n["initial_hash"]
            and r["reset_camera_sha256"] == n["reset_camera_sha256"]
            for r in matched
        )
        assert all(len(bytes.fromhex(r["applied_sha256"])) == 32 for r in matched + [n])
    for arm in ("native-flux", "smolvla", "shadow", "zero", "state", "rgb", "flux"):
        subset = (
            native if arm == "native-flux" else [r for r in rows if r["arm"] == arm]
        )
        assert {r["seed"] for r in subset} == CASES
        yield {
            "arm": arm,
            "complete": sum(r["success"] for r in subset),
            "score": mean(r["score"] for r in subset),
            "stops": sum(bool(r["protective_stop"]) for r in subset),
            "max_cumulative_s": max(r["cumulative_act_s"] for r in subset),
            "max_case_p95_s": None
            if arm == "native-flux"
            else max(r["p95_act_s"] for r in subset),
        }


if __name__ == "__main__":
    print(json.dumps(list(verify()), indent=2))
