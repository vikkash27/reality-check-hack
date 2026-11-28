"""Matched development-only trained-checkpoint gate before independent testing."""

import argparse
import json
import os
from pathlib import Path

from evaluate import rollout
from runtime import MolmoPolicy
import torch


def main():
    p = argparse.ArgumentParser()
    p.add_argument("old", type=Path)
    p.add_argument("candidate", type=Path)
    p.add_argument("cases", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--old-sha", required=True)
    p.add_argument("--new-sha", required=True)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    hashes = {}
    for label, path, expected in [
        ("previous", args.old, args.old_sha),
        ("phase_aware", args.candidate, args.new_sha),
    ]:
        with path.open("rb") as checkpoint:
            actual = __import__("hashlib").file_digest(checkpoint, "sha256").hexdigest()
        hashes[label] = dict(
            expected=expected, actual=actual, bytes=path.stat().st_size
        )
        if actual != expected:
            raise ValueError(f"Checkpoint checksum mismatch for {label}: {actual}")
    print("CHECKPOINTS_VERIFIED", json.dumps(hashes), flush=True)
    os.environ["MOLMO_EXECUTE_PREFIX"] = "8"
    cases = json.loads(args.cases.read_text())
    policy = MolmoPolicy(args.old)
    policy.load()
    # Warm-ups use only the existing allowed diagnostic observation.
    import base64

    sample = json.loads(Path("/inputs/sample/sample.json").read_text())
    obs = dict(step=0, proprio=sample["proprio"], instruction=sample["instruction"])
    for phase in ("images", "goal"):
        obs[phase] = {
            v: base64.b64encode(
                Path(f"/inputs/sample/{phase}-{v}.jpg").read_bytes()
            ).decode()
            for v in ("wrist", "left", "right")
        }
    for _ in range(3):
        policy.act(obs)
    record = dict(
        checkpoint_hashes=hashes,
        old=str(args.old),
        candidate=str(args.candidate),
        load_s=policy.load_s,
        execute_prefix=8,
        horizon=16,
        untimed_warmup_s=policy.calls.copy(),
        paired=[],
    )
    for case in cases:
        paired = {}
        for arm, checkpoint in [
            ("previous", args.old),
            ("phase_aware", args.candidate),
        ]:
            policy.replace_expert(checkpoint)
            os.environ["MOLMO_SAVE_FRAME_DIR"] = str(args.out / "frames" / arm)
            paired[arm] = rollout(policy, case["seed"], case["room"], case["spec"])
        if paired["previous"]["reset"] != paired["phase_aware"]["reset"]:
            raise ValueError("Development starts differ between trained checkpoints")
        record["paired"].append(
            dict(seed=case["seed"], job=case["job"], teacher=case["teacher"], **paired)
        )
        (args.out / "report.json").write_text(
            json.dumps(record, indent=2, allow_nan=False) + "\n"
        )
        print(
            "DEV_TRIAL",
            json.dumps(
                dict(
                    seed=case["seed"],
                    job=case["job"],
                    results={
                        a: {
                            k: r.get(k)
                            for k in (
                                "initiated",
                                "pickup",
                                "success",
                                "steps",
                                "stop",
                                "act_s",
                            )
                        }
                        for a, r in paired.items()
                    },
                )
            ),
            flush=True,
        )
    passed = {
        row["job"]
        for row in record["paired"]
        if row["phase_aware"].get("pickup")
        and row["phase_aware"]["success"]
        and not row["phase_aware"].get("stop")
    }
    record["gate"] = dict(
        passed=len(passed) >= 2,
        successful_task_types=sorted(passed),
        required_task_types=2,
        next="Fresh confirmation and public regression only after this gate passes",
    )
    record["peak_gpu_bytes"] = torch.cuda.max_memory_allocated()
    (args.out / "report.json").write_text(
        json.dumps(record, indent=2, allow_nan=False) + "\n"
    )
    print("DEV_GATE", json.dumps(record["gate"]), flush=True)


if __name__ == "__main__":
    main()
