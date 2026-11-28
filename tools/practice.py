"""Run the official Docker practice launcher with the team's conservative time gate."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import shlex
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--weights", type=Path, help="Local complete model snapshot")
    source.add_argument("--model", help="Public Hugging Face model URL")
    parser.add_argument("--revision", help="Hugging Face model revision")
    parser.add_argument("--seeds", default="0-3")
    parser.add_argument("--tasks", default="bolt_to_tray,bolt_and_nut_to_fixture")
    parser.add_argument("--gpus", default="all", help="Use none for CPU / Docker on Mac")
    parser.add_argument("--act-budget", type=float, default=60.0, help="Cumulative request budget; official pack says 90, team gate defaults to 60")
    parser.add_argument("--max-steps", type=int)
    parser.add_argument("--engine", default="http://127.0.0.1:8090")
    parser.add_argument("--journal-dir", type=Path)
    parser.add_argument("--dry-run", action="store_true", help="Print the exact command without running Docker")
    args = parser.parse_args()
    if not math.isfinite(args.act_budget) or args.act_budget <= 0:
        parser.error("--act-budget must be a finite positive number")
    if args.max_steps is not None and args.max_steps <= 0:
        parser.error("--max-steps must be positive")
    config = json.loads((ROOT / "configs/participant_pack.json").read_text())
    pack = ROOT / config["import_destination"]
    python = pack / "runner/.venv/bin/python"
    command = [str(python), "-m", "practice", "run", "--repo", str(ROOT),
               "--release", str(ROOT / "docs/competition/runtime/release.json"),
               "--engine", args.engine, "--tasks", args.tasks, "--seeds", args.seeds,
               "--judged", "--scenario-seconds", str(args.act_budget), "--gpus", args.gpus,
               "--policy-ready-timeout", "1800"]
    if args.weights:
        command += ["--weights-dir", str(args.weights.expanduser().resolve())]
    else:
        command += ["--model", args.model]
    if args.revision:
        if not args.model:
            parser.error("--revision applies to --model")
        command += ["--revision", args.revision]
    if args.max_steps is not None:
        command += ["--max-steps", str(args.max_steps)]
    if args.journal_dir:
        command += ["--journal-dir", str(args.journal_dir.expanduser().resolve())]
    stream = sys.stdout if args.dry_run else sys.stderr
    print(f"Working directory: {pack}", file=stream)
    print(shlex.join(command), file=stream, flush=True)
    if args.dry_run:
        return 0
    if not pack.is_dir():
        parser.error("Import the supplied pack first: make pack PACK_ZIP=/path/to/reality-check-contestant-pack.zip")
    if not python.is_file():
        parser.error(f"Prepare practice dependencies first: cd {shlex.quote(str(pack / 'runner'))} && uv sync --group practice")
    if shutil.which("docker") is None:
        parser.error("Docker is unavailable. Use a Docker GPU host, or follow docs/competition/contestants/PRACTICE.md for native development.")
    if shutil.which("git") is None:
        parser.error("Git is unavailable; practice exports a committed Git revision.")
    top = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "--show-toplevel"], text=True, capture_output=True)
    if top.returncode or Path(top.stdout.strip()).resolve() != ROOT:
        parser.error("The policy directory must be the root of its own Git repository.")
    committed = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "--verify", "HEAD"], capture_output=True)
    if committed.returncode:
        parser.error("Practice tests a Git commit. Commit the intended policy first.")
    status = subprocess.run(["git", "-C", str(ROOT), "status", "--porcelain", "--untracked-files=normal"],
                            text=True, capture_output=True, check=True)
    if status.stdout.strip():
        parser.error("Practice tests committed code. Commit the intended changes before running; "
                     "this wrapper never silently tests an older commit.")
    if args.weights and not args.weights.expanduser().is_dir():
        parser.error("--weights must point to a complete local snapshot directory")
    return subprocess.run(command, cwd=pack).returncode


if __name__ == "__main__":
    raise SystemExit(main())
