"""Audit frozen hybrid rollouts against both archived controls, with GPU bridge timings."""

import argparse
import json
import statistics
from collections import Counter
from pathlib import Path

from .compare import HERE, read_case, summarize
from .traces import verified_trace


def latency(rows, samples):
    def distribution(values):
        ordered = sorted(values)
        return {
            "median": statistics.median(values),
            "p95": ordered[(95 * len(ordered) + 99) // 100 - 1],
            "max": max(values),
        }

    remote = [c for c in samples if c is not None]
    return {
        "requests": len(remote),
        "retried_requests": sum(r["retries"] for r in remote),
        "gpu_inference_s": distribution([r["gpu_inference_s"] for r in remote]),
        "server_queue_s": distribution([r["server_queue_s"] for r in remote]),
        "http_round_trip_s": distribution([r["round_trip_s"] for r in remote]),
        "client_transport_s": distribution(
            [
                r["round_trip_s"] - r["gpu_inference_s"] - r["server_queue_s"]
                for r in remote
            ]
        ),
        "per_episode_full_bridge_s": distribution([r["policy_seconds"] for r in rows]),
        "per_episode_gpu_plus_local_policy_excluding_bridge_s": distribution(
            [r["estimated_policy_seconds_without_bridge"] for r in rows]
        ),
        "per_episode_gpu_plus_local_over_60s": sum(
            r["estimated_policy_seconds_without_bridge"] > 60 for r in rows
        ),
    }


def verify_case_group(groups):
    ref = groups[0]
    for row in groups[1:]:
        for key in ("case", "initial_hash", "reset_camera_sha256", "posture"):
            if row[key] != ref[key]:
                raise ValueError(f"Different {key} for {row['case']}")
        if (
            row["max_controller_target_error_rad"] is not None
            and row["max_controller_target_error_rad"] > 1e-8
        ):
            raise ValueError("Transmitted target mismatch")


def analyze(panel, smoke):
    evidence = HERE / "evidence"
    chosen = json.loads((HERE / "panel.json").read_bytes())["cases"]
    public = json.loads((smoke / "freeze.json").read_bytes())["cases"]
    if {c["seed"] for c in public} != {7942100, 7942104, 7942106}:
        raise ValueError("Unexpected public calibration cases")
    if (
        json.loads((panel / "freeze.json").read_bytes())["model_sha256"]
        != json.loads((smoke / "freeze.json").read_bytes())["model_sha256"]
    ):
        raise ValueError("Different weights on smoke and panel")
    results = {}
    for label, cases, groups in [
        (
            "panel",
            chosen,
            [
                ("champion", evidence / "champion"),
                ("act", evidence / "selected"),
                ("hybrid-normal", panel),
            ],
        ),
        (
            "public_ablations",
            public,
            [
                ("recorded", evidence / "pilot/obstruction"),
                ("hybrid-normal", smoke),
                ("hybrid-zero", smoke),
                ("hybrid-mean", smoke),
            ],
        ),
    ]:
        rows = {k: [] for k, _ in groups}
        times = {k: [] for k, _ in groups}
        patterns = Counter()
        for case in cases:
            matched = []
            for arm, folder in groups:
                report = read_case(folder, **case, arm=arm)
                rows[arm].append(report)
                matched.append(report)
                if arm.startswith("hybrid-"):
                    data = json.loads(
                        verified_trace(folder / f"{case['seed']}-{arm}.json")
                    )
                    times[arm].extend(c["remote"] for c in data["calls"])
            verify_case_group(matched)
            patterns[",".join(r["arm"] for r in matched if r["success"]) or "none"] += 1
        results[label] = {
            "arms": {a: summarize(r) for a, r in rows.items()},
            "latency": {a: latency(rows[a], s) for a, s in times.items() if s},
            "paired_success_patterns": dict(patterns),
            "verified_reset_and_six_views": len(cases),
            "verified_action_digests": len(cases) * len(groups),
            "max_command_error_rad": max(
                r["max_controller_target_error_rad"] or 0.0
                for col in rows.values()
                for r in col
            ),
        }
    return results


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("panel", type=Path)
    p.add_argument("smoke", type=Path)
    print(json.dumps(analyze(**vars(p.parse_args())), indent=2))
