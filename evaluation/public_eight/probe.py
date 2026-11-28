"""Sandbox supervisor. The participant runs as UID 10001 with local model files."""

import base64
import gzip
import json
import os
import shutil
from pathlib import Path

from run88_probe import emit, run


def main():
    weights = Path("/weights")
    weights.mkdir(exist_ok=True)
    for name in json.loads(Path("/gate/inputs.json").read_text())["weights"]:
        local = Path("/calibration") / name
        source = local if local.is_file() else Path("/snapshot") / name
        target = weights / name
        target.parent.mkdir(exist_ok=True, parents=True)
        shutil.copyfile(source, target)
    run(os.environ["PUBLIC_TASK"])
    for journal in sorted(Path("/scratch/journals").glob("episode-*.jsonl")):
        calls = []
        first_motion = None
        actions = []
        targets = []
        for line in journal.open():
            row = json.loads(line)
            if row["type"] == "episode_start":
                task, seed = row["task_id"], row["seed"]
            elif row["type"] == "reset":
                initial = row["response"]
            elif row["type"] == "step":
                calls.append([row["step"], row["applied"], row["act_ms"]["total"]])
                command = row["action"]
                primitive = (
                    command["actions"]
                    if command["type"] == "action_chunk"
                    else [command]
                )
                actions.extend(primitive[: row["applied"]])
            elif (
                row["type"] == "engine_response" and row["response"]["info"]["applied"]
            ):
                state = row["response"]["simulator_state"]
                targets.append(state["target"])
                if (
                    first_motion is None
                    and state["target"] != initial["simulator_state"]["target"]
                ):
                    first_motion = {
                        "step": row["step"],
                        "target_before": initial["simulator_state"]["target"],
                        "target_after": state["target"],
                        "q_before": initial["observation"]["proprio"]["joint_pos"],
                        "q_after": row["response"]["observation"]["proprio"][
                            "joint_pos"
                        ],
                    }
        emit(
            "calls",
            {
                "task": task,
                "seed": seed,
                "requests": calls,
                "first_motion": first_motion,
            },
        )
        evidence = json.dumps(
            {"commands": actions, "targets": targets}, separators=(",", ":")
        ).encode()
        payload = base64.b64encode(gzip.compress(evidence, mtime=0)).decode()
        for offset in range(0, len(payload), 12000):
            emit(
                "action_fragment",
                {
                    "task": task,
                    "seed": seed,
                    "offset": offset,
                    "total": len(payload),
                    "data": payload[offset : offset + 12000],
                },
            )
    observer = Path("/scratch/public-observations.jsonl")
    emit(
        "observer",
        [json.loads(line) for line in observer.open()] if observer.exists() else [],
    )
    emit(
        "routes",
        [
            line.split("PUBLIC_EIGHT_ROUTE ", 1)[1]
            for line in Path("/scratch/policy.log").read_text().splitlines()
            if "PUBLIC_EIGHT_ROUTE " in line
        ],
    )


if __name__ == "__main__":
    main()
