"""Replay the eight declared public cases and record immutable policy call/action traces."""

import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from . import coverage, coverage_policy
from .coverage_batch import read, save


class PublicTraceProcess(coverage_policy.PolicyProcess):
    requested = None
    measured_calls = None

    def __init__(self, *args, **kwargs):
        worker = Path(__file__).with_name("public_trace_policy_worker.py")
        with patch.object(coverage_policy, "__file__", str(worker)):
            super().__init__(*args, **kwargs)

    def act(self, packet, timeout):
        response = super().act(packet, timeout)
        values = (
            response["actions"] if response["type"] == "action_chunk" else [response]
        )
        self.requested.append({"step": packet["step"], "actions": values})
        return response

    def close(self):
        self.logs.seek(0)
        raw = self.logs.read().decode(errors="replace")
        for line in raw.splitlines():
            if line.startswith("RC_PUBLIC_DIAG "):
                self.measured_calls.append(
                    json.loads(line.removeprefix("RC_PUBLIC_DIAG "))
                )
        super().close()


def replay_case(case, args):
    opts = SimpleNamespace(**args)
    coverage.init_worker(opts)
    schema = coverage._CONTEXT[1].schema
    original_parse = schema.parse_action
    normalized = []

    def traced_parse(packet):
        actions = original_parse(packet)
        normalized.extend([[*item.values, float(item.gripper)] for item in actions])
        return actions

    PublicTraceProcess.requested = []
    PublicTraceProcess.measured_calls = []
    with (
        patch.object(coverage, "PolicyProcess", PublicTraceProcess),
        patch.object(schema, "parse_action", side_effect=traced_parse),
    ):
        row = coverage.run_case(case)
    row["runner_action_rows"] = normalized[: row["steps"]]
    row["requested_packets"] = PublicTraceProcess.requested
    row["policy_calls_observed"] = PublicTraceProcess.measured_calls
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pack", type=Path, required=True)
    parser.add_argument(
        "--bundle", type=Path, default=coverage.ROOT / "configs/modular_coverage"
    )
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--policy-python", type=Path, required=True)
    parser.add_argument("--pinned-result", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    os.environ.update(
        RC_SAFETY_STOP="enforce",
        RC_RENDER_OFFSAMPLES="0",
        OPENBLAS_NUM_THREADS="1",
        OMP_NUM_THREADS="1",
    )
    coverage.verify_pack(args.pack / "engine", args.bundle)
    pin = read(args.pinned_result / "run.json")
    candidate = pin["source"]
    source_hashes = coverage.file_hashes(args.source)
    weights_hashes = coverage.file_hashes(args.weights)
    if (source_hashes, weights_hashes) != (
        candidate["source_sha256"],
        candidate["weights_sha256"],
    ):
        raise ValueError("Public trace requires original release source and weights")
    codes = {
        p.name: coverage.sha(p)
        for p in (
            Path(__file__),
            Path(__file__).with_name("public_trace_policy_worker.py"),
            Path(coverage.__file__),
            Path(coverage_policy.__file__),
        )
    }
    opts = {
        "expert": None,
        "policy": args.source.resolve(),
        "weights": args.weights.resolve(),
        "engine": (args.pack / "engine").resolve(),
        "sdk_path": (args.pack / "starter/rc_sdk").resolve(),
        "bundle": args.bundle.resolve(),
        "policy_python": args.policy_python.absolute(),
        "entry_point": read(args.source / "manifest.json")["entry_point"],
        "panel": "public",
        "profile": "public",
        "cap": 1200,
        "trace_actions": True,
    }
    args.out.mkdir(parents=True, exist_ok=False)
    save(
        args.out / "run.json",
        {
            "candidate": candidate,
            "sealed_bank": pin["release_bank_sha256"],
            "archived_run_sha256": coverage.sha(args.pinned_result / "run.json"),
            "diagnostic_code": codes,
        },
    )
    cases = [
        (task, seed) for task in coverage.PUBLIC_TASKS for seed in coverage.PUBLIC_SEEDS
    ]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        jobs = [pool.submit(replay_case, case, opts) for case in cases]
        for job in as_completed(jobs):
            row = job.result()
            filename = f"public-{row['task']}-{row['seed']}.json"
            original = read(args.pinned_result / filename)
            if (row["initial_state_sha256"], row["reset_view_sha256"]) != (
                original["initial_state_sha256"],
                original["reset_view_sha256"],
            ):
                raise ValueError("Replayed public reset does not match cached evidence")
            row["score_matches_uninstrumented"] = all(
                row[f] == original[f]
                for f in ("success", "precision", "steps", "score")
            )
            save(args.out / filename, row)
            print(
                json.dumps(
                    {
                        k: row.get(k)
                        for k in (
                            "task",
                            "seed",
                            "steps",
                            "status",
                            "score_matches_uninstrumented",
                            "error",
                        )
                    }
                ),
                flush=True,
            )


if __name__ == "__main__":
    main()
