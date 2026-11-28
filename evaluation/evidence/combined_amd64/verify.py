"""Check the recorded public releases, self-tests, case identities and terminated meters."""
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
CASES = ("bolt_to_tray", "bolt_and_nut_to_fixture")


def load(path):
    return json.loads(path.read_text())


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def verify():
    root = ROOT / "run"
    launch = load(root / "launch.json")
    inputs = load(root / "inputs.json")
    registry = load(root / "registry.json")
    assert registry["os"] == "linux" and registry["architecture"] == "amd64"
    assert launch["v13_image"] == registry["repository"] + "@" + registry["manifest_sha256"]
    assert launch["v13_config_digest"] == registry["config_sha256"]
    assert launch["source_revision"] == "c30e5172294a2f3a14319cd096f0668f50b4fcef"
    for name, field in (("launch.py", "launcher_sha256"), ("probe.py", "probe_sha256")):
        assert hashlib.sha256((ROOT / name).read_bytes()).hexdigest() == launch[field]
    assert inputs["submission"]["scripts/selftest.py"] == launch["official_selftest_sha256"]
    assert inputs["weights"]["calibration.npz"] == "a52fd0e9b106abe1fd365b623806644de684725c87555915fe491c435ce78060"
    assert load(ROOT / "startup_attempt/inputs.json") == inputs
    cost = 0
    sandboxes = set()
    for directory in (ROOT / "startup_attempt", root):
        usage = load(directory / "usage.json")
        meters = {r["sandbox_id"]: r for r in usage["sandboxes"]}
        assert len(meters) == 2
        for task in CASES:
            case = load(directory / (task + ".json"))
            assert case["task"] == task and case["seed"] == 0
            assert case["sandbox_id"] not in sandboxes
            sandboxes.add(case["sandbox_id"])
            meter = meters[case["sandbox_id"]]
            assert meter["finished_utc"] > meter["started_utc"] and case["terminate_returned"]
            assert case["identity"]["arch"] == "x86_64" and case["identity"]["os"] == "Linux"
            for key in inputs:
                assert case["identity"][key] == digest(inputs[key])
            assert case["selftest"]["exit"] == 0 and case["selftest"]["stdout"].strip().endswith("ALL PASS")
            if directory != root:
                assert case["exit"] and "scratch_unwritable" in case["policy_log_tail"]
                continue
            assert case["exit"] == case["runner"]["exit"] == 0
            assert case["runtime"]["ready"]["contract"] == "v0"
            assert case["runtime"]["ready"]["schema_version"] == 3
            assert case["engine"]["ready"]["tasks"] == [task]
            assert case["runner"]["argv"][-4:] == ["--max-steps", "1200", "--journal-dir", "/scratch/journals"]
            rows = case["runner"]["report"]["episodes"]
            assert len(rows) == 1
            row = rows[0]
            journal = case["journal"]
            assert (row["seed"], row["task"]) == (0, task)
            assert row["failure_code"] is None and row["act"]["calls"] > 0
            assert row["steps"] == journal["substeps"] == journal["episode_end"]["steps"]
            assert row["steps"] == 1200 or (row["success"] and journal["episode_end"]["outcome"] == "success")
            assert journal["reset"]["episode_id"] == journal["episode_start"]["episode_id"]
            assert journal["reset"]["observation"]["task_id"] == task
            for views in ("goal_digests", "image_digests"):
                assert set(journal["reset"]["observation"][views]) == {"wrist", "left", "right"}
            print(f"{task}: success={row['success']} score={row['score']:.4f}, {row['steps']} steps")
        cost += usage["estimated_compute_usd"]
    print(f"{len(sandboxes)} stopped sandboxes, estimated compute ${cost:.6f}")


if __name__ == "__main__":
    verify()
