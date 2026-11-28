"""Run one saved planner against the native public simulator on the local machine."""
import fcntl
import json
import os
from pathlib import Path
import subprocess
from tempfile import mkdtemp

from data_pipeline.sim.engine import engine_dir

PREDICTIONS = {
    "astra": "planners/astra.json",
    "neon": "planners/neon.json",
    "qwen": "qwen/submission.json",
}
TASKS = ("bolt_to_tray", "bolt_and_nut_to_fixture")
TIMEOUT_SECONDS = 120


def run_trial(root: Path, request: dict) -> dict:
    if not isinstance(request, dict) or set(request) != {"planner", "task", "seed"}:
        raise ValueError("Choose a saved planner, public task and integer seed.")
    planner, task, seed = (request[k] for k in ("planner", "task", "seed"))
    if not isinstance(planner, str) or planner not in PREDICTIONS or task not in TASKS:
        raise ValueError("Choose an available planner and a public simulator task.")
    if type(seed) is not int or not 0 <= seed <= 4294967295:
        raise ValueError("Seed must be an integer from 0 to 4294967295.")
    root = root.resolve()
    trials = root / ".local/planner-trials"
    trials.mkdir(parents=True, exist_ok=True)
    with (trials / "active.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise BlockingIOError("A planner trial is running. Retry when it finishes.") from exc
        try:
            engine = engine_dir()
        except FileNotFoundError as exc:
            raise RuntimeError(str(exc)) from exc
        python = Path(os.environ.get("RC_ENGINE_PYTHON") or os.environ.get("ENGINE_PYTHON")
                      or engine / ".venv/bin/python").expanduser()
        if not python.is_file() or not os.access(python, os.X_OK):
            raise RuntimeError(f"Native engine Python unavailable at {python}. Set RC_ENGINE_PYTHON to the engine interpreter.")
        folder = Path(mkdtemp(prefix=f"{planner}-{seed}-", dir=trials))
        report = folder / "report.json"
        journal_dir = folder / "journals"
        log = folder / "rollout.log"
        packet = root / "evaluation/bench_site/data/planner-packet.json"
        predictions = root / "evaluation/evidence" / PREDICTIONS[planner]
        command = [str(python), "-m", "evaluation.challengers.hybrid.rollout", "--task", task,
                   "--seeds", str(seed), "--out", str(report), "--journal-dir", str(journal_dir),
                   "--prompt", str(packet), "--predictions", str(predictions)]
        env = dict(os.environ, RC_ENGINE_DIR=str(engine), PYTHONPATH=os.pathsep.join(
            str(p) for p in (root, root / "rc_sdk", root / ".local/playground/cv413")))
        try:
            with log.open("xb") as stream:
                child = subprocess.run(command, cwd=root, env=env, stdout=stream, stderr=subprocess.STDOUT,
                                       timeout=TIMEOUT_SECONDS)
        except subprocess.TimeoutExpired as exc:
            raise RuntimeError(f"Trial exceeded {TIMEOUT_SECONDS} seconds. See {log.relative_to(root)}.") from exc
        if child.returncode:
            with log.open("rb") as file:
                file.seek(max(0, log.stat().st_size - 2048))
                tail = file.read().decode(errors="replace").splitlines()
            reason = tail[-1][:360] if tail else f"Exit code {child.returncode}"
            raise RuntimeError(f"Native replay failed. Check engine packages and cached calibration. {reason} "
                               f"See {log.relative_to(root)}.")
        result = json.loads(report.read_text())
        row, = result["episodes"]
        journal = journal_dir / f"episode-{seed}.jsonl"
        if row["seed"] != seed or result["task"] != task or not journal.is_file():
            raise RuntimeError(f"Incomplete trial artifacts. See {report.relative_to(root)}.")
        summary = {key: row[key] for key in ("instruction", "success", "score", "steps", "policy_s",
                                              "wall_s", "action_sha256")}
        diagnostics = row["diagnostics"]
        return dict(**request, **summary, model=result["planner"]["model"], revision=result["planner"]["revision"],
                    skills=diagnostics["plan"]["skills"], reason=diagnostics["reason"], case_id=row["case_id"],
                    report_path=str(report.relative_to(root)), journal_path=str(journal.relative_to(root)),
                    log_path=str(log.relative_to(root)))
