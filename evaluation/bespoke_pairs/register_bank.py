"""Register archived pure-VLA physical results against the frozen four-start development bank."""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import tempfile


ARCHIVE_SHA = "160f07cc34757553f874330552fbb7e4b3b04d8b439d4515ecd7f8197b7b7390"
FIT_SHA = "93074d4dae8255cb9de7f8f43c60739292421f1865134e2bed7328bf407fb0b4"
PROTOCOL_SHA = "e727965c9562d9b03d70860189738cca57784246852e1712abf40b821d3e5527"
BENCH_SHA = "fe4dde75b7b588631ec61c28f8b6c8ace0c54e69291b97dbf994ec9e26655221"
MODEL_REV = "b320d79224a348fab656c032bbcddc96817266af"
BENCH_REV = "982ba717bbaa4c3de18014ec2808cf262fea4daa"
SEEDS = tuple(range(7688102, 7688106))
MATCH = ("seed", "room", "goals", "instruction", "reset")


def digest(data):
    return sha256(data).hexdigest()


def require(ok, message):
    if not ok:
        raise ValueError(message)


def checked(path, expected):
    data = path.read_bytes()
    require(digest(data) == expected, f"SHA256 mismatch: {path}")
    return data


def git_sha(revision, relative):
    # Read the exact frozen object even if the live training checkout has advanced.
    data = subprocess.check_output(["git", "-C", str(Path(__file__).resolve().parent),
                                    "show", f"{revision}:{relative}"])
    return digest(data)


def original_key(case):
    return {key: case[key] for key in MATCH}


def case_receipt(case, reference, family):
    identity = original_key(reference)
    require(original_key(case) == identity, f"Unmatched start or goal at seed {case['seed']}")
    stop = case.get("stops")
    guard = isinstance(stop, dict) and "evaluator_force_stop_n" in stop
    native = stop if isinstance(stop, dict) and "limit" in stop else None
    statuses = case.get("goal_status")
    settled = None if not statuses else all(g["met"] and g["released"] and g["at_rest"] for g in statuses)
    return {
        "start": identity, "family": family,
        "start_sha256": digest(json.dumps(identity, sort_keys=True, separators=(",", ":")).encode()),
        "first_target_robot_contact": case.get("target_contact"),
        "peak_lift_mm": case.get("peak_lift_mm"),
        "bilateral_lift_ticks": case.get("bilateral_lift_ticks"),
        "correct_object_carried": case.get("transferred"),
        "first_observed_events": case.get("first_steps"),
        "wrong_objects_moved": case.get("wrong_object"),
        "goals_at_terminal": statuses, "settled_correct_release": settled,
        "completed": case.get("placed"), "native_score": case.get("score"),
        "native_stop": native,
        "native_stop_observed": True if native else (None if guard or "stops" not in case else False),
        "evaluator_force_stop": stop if guard else None, "peak_tcp_force_n": case.get("peak_tcp_force_n"),
        "steps": case.get("steps"), "calls": case.get("calls"), "local_model_act_seconds": case.get("native_act_s"),
        "local_model_act_p95_ms": case.get("act_p95_ms"), "episode_wall_seconds": case.get("elapsed_s"),
        "http_act_seconds": None, "applied_sha256": case.get("applied_sha256"),
    }


def write_immutable(path, value):
    data = (json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n").encode()
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent) as temporary:
        temporary.write(data)
        temporary.flush()
        try:
            os.link(temporary.name, path)
        except FileExistsError:
            require(path.read_bytes() == data, f"Conflicting immutable receipt at {path}")
    return path


def register(args):
    directory = args.bank
    archive = json.loads(checked(directory / "physical.json", ARCHIVE_SHA))
    fit = json.loads(checked(directory / "report.json", FIT_SHA))
    protocol_path = directory.parent / "spatial-eval/preregister.json"
    protocol = json.loads(checked(protocol_path, PROTOCOL_SHA))
    require(tuple(protocol["primary_seeds"]) == SEEDS and protocol["pack"] == archive["pack"], "Wrong panel")
    families = dict(zip(SEEDS, protocol["primary_families"], strict=True))
    reference = archive["results"]["recovery"]
    baseline = {(c["seed"], "original"): c for c in reference["cases"]}
    baseline[(7688103, "far-counterfactual")] = reference["coherent_twin_swap"]
    require(set(baseline) == {(s, "original") for s in SEEDS} | {(7688103, "far-counterfactual")}, "Incomplete archive")
    require(git_sha(BENCH_REV, "evaluation/challengers/pure_vla/benchmark.py") == BENCH_SHA, "Wrong scorer")
    source = {name: git_sha(MODEL_REV, f"training/pure_vla/{name}") for name in ("model.py", "participant.py")}
    entries = []
    if args.intermediate:
        data = args.intermediate.read_bytes()
        report = json.loads(data)
        require(args.checkpoint and args.model_source, "Supply --checkpoint and --model-source for intermediate")
        checked(args.checkpoint, report["weights"])
        checked(args.model_source, report["model_source_sha256"])
        checked(protocol_path.with_name("score.py"), report["scorer_sha256"])
        require(report["mode"] == "spatial" and report["protocol_sha256"] == PROTOCOL_SHA
                and report["benchmark_sha256"] == BENCH_SHA and report["pack"] == archive["pack"],
                "Intermediate report does not identify this frozen bank")
        entries.append(("spatial", report["weights"], report["cases"], digest(data),
                        {"model_sha256": report["model_source_sha256"], "scorer_sha256": report["scorer_sha256"]}))
    else:
        for name, arm in archive["results"].items():
            weights = arm["sha256"]
            checked(directory / name / "model.pt", weights)
            require(fit["arms"][name]["sha256"] == weights, "Training and rollout weights differ")
            cases = [dict(c, variant="original") for c in arm["cases"]]
            cases.append(dict(arm["coherent_twin_swap"], variant="far-counterfactual"))
            entries.append((name, weights, cases, ARCHIVE_SHA,
                            {"model_source_revision": MODEL_REV, "source_files": source, "fit_sha256": FIT_SHA}))

    for name, weights, cases, receipt_sha, provenance in entries:
        rows = {}
        for case in cases:
            key = case["seed"], case["variant"]
            require(key in baseline and key not in rows, f"Unexpected or duplicate case {key}")
            row = case_receipt(case, baseline[key], families[key[0]])
            if name in ("recovery", "control") and key == (7688105, "original"):
                audit_path = directory.parent / f"carry-audit-v2/{name}.json"
                if audit_path.exists():
                    audit_data = audit_path.read_bytes()
                    audit = json.loads(audit_data)
                    require(audit["sha256"] == row["applied_sha256"] == audit["reference_sha256"]
                            and audit["seed"] == key[0] and audit["arm"] == name and audit["pack"] == archive["pack"],
                            "Supplementary carry trace differs from the frozen trajectory")
                    row["carry_trace"] = {k: audit[k] for k in ("first_lift", "first_xy_entry", "first_open_after_lift",
                                                                  "max_commanded_open_after_lift", "terminal")}
                    row["carry_trace_sha256"] = digest(audit_data)
            rows[key] = row
        receipt = {
            "arm": name, "checkpoint_sha256": weights, "source_report_sha256": receipt_sha,
            "provenance": provenance, "benchmark_sha256": BENCH_SHA, "benchmark_revision": BENCH_REV,
            "pack": archive["pack"], "protocol_sha256": PROTOCOL_SHA, "anchor_sha256": ARCHIVE_SHA,
            "primary": {str(s): rows.get((s, "original")) for s in SEEDS},
            "separate_far_counterfactual": rows.get((7688103, "far-counterfactual")),
            "observed_primary": sum((s, "original") in rows for s in SEEDS),
            "scope": "Four matched development starts. Null cases and missing measurements are unknown.",
            "carry_criterion": "Both finger pads, vertical lift >=35 mm and horizontal displacement >=50 mm of requested object.",
            "runtime": "CPU model.act plus JPEG preprocessing in process. Cumulative limit 60 s. HTTP and judged timing unavailable.",
            "safety": "Engine protective stops enabled. Extra evaluator 150 N guard takes reporting precedence if simultaneous.",
        }
        # A later partial report or additional verified carry evidence gets a distinct snapshot.
        snapshot = digest(json.dumps(receipt, sort_keys=True, allow_nan=False).encode())
        print(write_immutable(args.out / weights / f"{snapshot}.json", receipt))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bank", required=True, type=Path)
    parser.add_argument("--out", type=Path, default=Path(".local/bespoke-pairs/registered"))
    parser.add_argument("--intermediate", type=Path)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--model-source", type=Path)
    register(parser.parse_args())
