"""Verify the frozen native rollout records without starting another GPU sandbox."""
import hashlib
import json
import math
from pathlib import Path

DIRECTORY = Path(__file__).resolve().parent
WORKER = DIRECTORY.parents[2] / "infra/modal/paired_policy_bank_worker.py"
TASKS = ("bolt_to_tray", "bolt_and_nut_to_fixture")
POLICIES = ("flux_v1", "hybrid")


def load(name):
    return json.loads((DIRECTORY / name).read_text())


def main():
    launch = load("launch.json")
    assert launch["exit_code"] == 0
    assert hashlib.sha256(WORKER.read_bytes()).hexdigest() == launch["worker_sha256"]
    assert load("usage.json")["gpu_seconds"] <= launch["max_sandbox_s"]
    rows = load("episodes.json")
    cases = {(r["task"], r["seed"], r["policy"]): r for r in rows}
    expected = {(task, seed, policy) for task in TASKS for seed in range(4) for policy in POLICIES}
    assert cases.keys() == expected and len(rows) == len(expected)
    summary = load("summary.json")
    assert summary["completed_pairs"] == summary["expected_pairs"] == len(expected) // 2
    assert len(summary["paired_cases"]) == len(expected) // 2
    grouped = {(r["task"], r["seed"]): r for r in summary["paired_cases"]}
    for task in TASKS:
        for seed in range(4):
            pair = [cases[task, seed, policy] for policy in POLICIES]
            for field in ("initial_observation_sha256", "initial_physics_sha256", "instruction"):
                assert pair[0][field] == pair[1][field], (task, seed, field)
            for row in pair:
                for field in ("initial_observation_sha256", "initial_physics_sha256", "actions_sha256",
                              "applied_state_hashes_sha256", "final_state_hash"):
                    assert len(bytes.fromhex(row[field])) == 32
                assert 0 < row["policy_calls"] <= row["steps"] <= row["policy_calls"] * 16
                assert 0 < row["steps"] <= 1200
                assert row["success"] or row["steps"] == 1200
                assert 0 < row["max_act_seconds"] <= row["act_seconds"]
                assert math.isfinite(row["score"]) and row["score"] >= 0
                assert grouped[task, seed][row["policy"]] == row["score"]
            assert grouped[task, seed]["hybrid_minus_flux"] == pair[1]["score"] - pair[0]["score"]
    for policy in POLICIES:
        scores = [r["score"] for r in rows if r["policy"] == policy]
        assert abs(summary["paired_mean"][policy] - sum(scores) / len(scores)) < 1e-10
    print("Verified 8 matched resets, 16 terminal episodes, clock and score summaries, worker SHA-256 and GPU cap.")


if __name__ == "__main__":
    main()
