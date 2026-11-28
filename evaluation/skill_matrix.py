"""Evaluate a policy on the team's four fastener tasks using the official episode loop."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[1]
MATRIX_CONFIG = ROOT / "configs/evaluation.json"


def groups(matrix, mode):
    for index, (room, seeds) in enumerate(matrix["room_seeds"].items()):
        tasks = [matrix["tasks"][index]] if mode == "screen" else matrix["tasks"]
        yield room, tasks, seeds if mode == "full" else seeds[:1]


def save(path, data):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    temp.replace(path)


def run(args):
    matrix = json.loads(MATRIX_CONFIG.read_text())["composition_suite"]
    pack = ROOT / ".local/contestant-pack"
    task_pack = ROOT / "configs/playground_tasks/fastener_skills.json"
    with urlopen(args.engine.rstrip("/") + "/readyz", timeout=15) as response:
        ready = json.load(response)
    if not ready.get("ready") or not set(matrix["tasks"]) <= set(ready["tasks"]):
        raise ValueError("Start a dedicated playground engine serving all four team tasks")
    args.output.mkdir(parents=True, exist_ok=False)
    mode = "smoke" if args.smoke else "screen" if args.screen else "full"
    summary = dict(protocol="team-composition-v1", mode=mode,
                   configured_cases=matrix["target_episodes"], max_steps=16 if args.smoke else None,
                   pack_revision=(pack / "PUBLISHED_FROM").read_text().strip(),
                   task_pack_sha256=hashlib.sha256(task_pack.read_bytes()).hexdigest(),
                   policy_revision=args.policy_revision, weights_revision=args.weights_revision,
                   provenance_basis="operator-supplied policy and weights pins", engine=ready,
                   transfer_tasks=matrix["transfer_tasks"], status="running", episodes=[])
    path = args.output / "summary.json"
    save(path, summary)
    env = dict(os.environ, PYTHONPATH=str(pack / "runner"))
    for room, tasks, seeds in groups(matrix, mode):
        group = args.output / room
        group.mkdir()
        command = [args.runner_python, "-m", "rc_runner.practice", "--engine", args.engine,
                   "--policy", args.policy, "--tasks", ",".join(tasks), "--room", room,
                   "--seeds", ",".join(map(str, seeds)), "--judged", "--scenario-seconds", "60",
                   "--journal-dir", str(group / "journals")]
        if args.smoke:
            command += ["--max-steps", "16"]
        save(group / "command.json", command)
        print(f"{room}: {len(seeds) * len(tasks)} episodes", flush=True)
        try:
            with (group / "report.json").open("w") as report, (group / "practice.log").open("w") as log:
                subprocess.run(command, env=env, stdout=report, stderr=log, check=True)
            raw = json.loads((group / "report.json").read_text())
            rows = raw["episodes"]
            expected = {(task, seed) for task in tasks for seed in seeds}
            if (raw.get("error") or raw.get("scorer") != "engine-v2" or len(rows) != len(expected)
                    or {(r["task"], r["seed"]) for r in rows} != expected):
                raise ValueError(f"Unexpected public engine report in {room}")
            summary["episodes"].extend(dict(room=room, **row) for row in rows)
        except Exception:
            summary.update(status="failed", failed_room=room)
            save(path, summary)
            raise
        save(path, summary)
    summary.update(status="finished", successful_episodes=sum(r["success"] for r in summary["episodes"]))
    save(path, summary)


def compare(baseline, candidate):
    """Return paired task evidence only for complete, uncapped, matching runs."""
    if baseline.get("mode") not in ("screen", "full") or baseline.get("max_steps") is not None:
        raise ValueError("Use a full-duration screen or matrix for policy comparison")
    settings = ("protocol", "mode", "max_steps", "pack_revision", "task_pack_sha256", "engine")
    if any(baseline[key] != candidate[key] for key in settings):
        raise ValueError("The runs used different cases, task definitions or runtime settings")
    matrix = json.loads(MATRIX_CONFIG.read_text())["composition_suite"]
    expected = {(task, room, seed) for room, tasks, seeds in groups(matrix, baseline["mode"])
                for task in tasks for seed in seeds}

    def index(report):
        rows = report["episodes"]
        result = {(row["task"], row["room"], row["seed"]): row for row in rows}
        if report["status"] != "finished" or set(result) != expected or len(rows) != len(expected):
            raise ValueError("Incomplete matrix, duplicate episode or unexpected case")
        for row in rows:
            if type(row.get("success")) != bool or not isinstance(row.get("score"), (int, float)) or not math.isfinite(row["score"]):
                raise ValueError("An unscored episode cannot establish a paired performance change")
        return result

    before, after = index(baseline), index(candidate)
    by_task = {}
    for task in matrix["tasks"]:
        keys = sorted(k for k in expected if k[0] == task)
        by_task[task] = {
            "cases": len(keys), "before_solved": sum(before[k]["success"] for k in keys),
            "after_solved": sum(after[k]["success"] for k in keys),
            "mean_score_change": sum(after[k]["score"] - before[k]["score"] for k in keys) / len(keys),
            "gained": [list(k[1:]) for k in keys if after[k]["success"] and not before[k]["success"]],
            "lost": [list(k[1:]) for k in keys if before[k]["success"] and not after[k]["success"]],
        }
    return {"mode": baseline["mode"], "cases": len(expected), "tasks": by_task,
            "baseline_weights": baseline["weights_revision"], "candidate_weights": candidate["weights_revision"]}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    if sys.argv[1:2] == ["compare"]:
        parser.add_argument("baseline", type=Path)
        parser.add_argument("candidate", type=Path)
        args = parser.parse_args(sys.argv[2:])
        result = compare(json.loads(args.baseline.read_text()), json.loads(args.candidate.read_text()))
        print(json.dumps(result, indent=2, allow_nan=False))
        raise SystemExit
    parser.add_argument("--engine", required=True, help="Dedicated engine serving the playground pack")
    parser.add_argument("--policy", required=True, help="Dedicated policy server")
    parser.add_argument("--policy-revision", required=True)
    parser.add_argument("--weights-revision", required=True)
    parser.add_argument("--runner-python", default=sys.executable)
    parser.add_argument("--output", type=Path, required=True)
    size = parser.add_mutually_exclusive_group()
    size.add_argument("--smoke", action="store_true", help="16 capped episodes across all rooms and tasks")
    size.add_argument("--screen", action="store_true", help="Four full-length trials, one task per room")
    run(parser.parse_args())
