"""Independent exploratory development arms using the existing trial runner."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

from training.scale_public_fit.bounded import BoundedCorrection
from training.scale_public_fit.model import digest
from . import runner


def trial(job):
    # Each worker's single trial owns its controller state, including target offset.
    runner.commands = BoundedCorrection()
    runner.trial(job)


def run(weights, dest, loader, workers):
    dest.mkdir(exist_ok=True, parents=True)
    config = dict(
        controls=["flux", "rgb", "state", "zero"],
        panel=runner.cases("development"),
        code=digest(Path(__file__)),
        runner=digest(Path(runner.__file__)),
        controller=digest(
            Path(__file__).parents[2] / "training/scale_public_fit/bounded.py"
        ),
        weights=digest(weights / "fit.json"),
    )
    freeze = dest / "freeze.json"
    if freeze.exists() and json.loads(freeze.read_bytes()) != config:
        raise ValueError("exploratory freeze mismatch")
    freeze.write_text(json.dumps(config, indent=2))
    with ProcessPoolExecutor(workers) as pool:
        list(
            pool.map(
                trial,
                [
                    (r, arm, weights, dest, loader)
                    for r in config["panel"]
                    for arm in config["controls"]
                    if not (dest / f"{r['seed']}-{arm}.json").exists()
                ],
            )
        )
    baseline = dest.parent / ("development-" + weights.name.split("-")[-1])
    rows = [json.loads(f.read_bytes()) for f in dest.glob("[0-9]*.json")]
    for r in rows:
        shadow = json.loads((baseline / f"{r['seed']}-shadow.json").read_bytes())
        if shadow["initial_hash"] != r["initial_hash"]:
            raise ValueError("bounded control reset mismatch")
    table = {}
    for arm in config["controls"]:
        subset = [r for r in rows if r["arm"] == arm]
        table[arm] = dict(
            cases=len(subset),
            complete=sum(r["success"] for r in subset),
            mean_score=sum(r["score"] for r in subset) / len(subset),
            stops=sum(bool(r["protective_stop"]) for r in subset),
        )
    (dest / "summary.json").write_text(json.dumps(table, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("weights", "dest", "loader"):
        p.add_argument(k, type=Path)
    p.add_argument("--workers", type=int, default=2)
    a = p.parse_args()
    run(a.weights, a.dest, a.loader, a.workers)
