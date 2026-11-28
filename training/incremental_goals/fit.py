"""Fit a prior on pocket demonstrations, then update it with tray data and rehearsal."""

import base64
import json
import os
import shutil
from collections import Counter
from hashlib import sha256
from pathlib import Path

import numpy as np

from .cases import checked, development, spec, training
from .prepare import export
from .selector import features, stem

TEACHER = "6f4dd7be7973a9fa5b839b2af4e53766ca4658e0b8fc005b649a140082553863"


def old_examples(shared):
    root = shared / "nut-teacher/dex11-rgb-v1"
    manifest = checked(root / "windows/manifest.json", TEACHER)
    rows = [r for r in manifest["windows"] if r["split"] == "train" and r["frame"] == 0]
    counts = Counter(r["parent"] for r in rows)
    for row in rows:
        if counts[row["parent"]] != 2:
            continue
        ep = manifest["source"]["episodes"][row["parent"] + "/" + row["variant"]]
        assert ep["admitted"] and ep["success"] and ep["replayed"] and not ep["stop"]
        assert ep["decoys_clear"] and ep["released"] and ep["hold"] >= 6
        obs = dict(
            step=0, instruction=ep["instruction"], proprio=ep["initial"]["proprio"]
        )
        for field, prefix in (("images", "0"), ("goal", "goal")):
            obs[field] = {}
            for camera, pin in ep["initial"][field].items():
                raw = (
                    root
                    / f"episodes/{ep['seed']}/{ep['size']}/jpeg/{prefix}-{camera}.jpg"
                ).read_bytes()
                assert sha256(raw).hexdigest() == pin
                obs[field][camera] = base64.b64encode(raw).decode()
        yield (
            dict(
                domain="pocket",
                seed=ep["seed"],
                size=ep["size"],
                reset=ep["initial"]["physics"],
                trajectory=ep["trajectory_sha256"],
            ),
            obs,
            ep["positions"][row["variant"]][:2],
        )


def new_examples(shared, run, exclusions, cases=None):
    from rc_engine.tasks.tabletop import TableTask

    for case in training(shared) if cases is None else cases:
        try:
            TableTask.from_pack(spec(case, 0))
        except ValueError as err:
            exclusions.append(
                dict(seed=case["seed"], reason=str(err), stage="task_validation")
            )
            continue
        rows = []
        for variant in [0, 1]:
            base = run / "train" / f"rgb-{case['seed']}-{variant}"
            row = json.loads(base.with_suffix(".json").read_bytes())
            obs = json.loads(base.with_suffix(".wire").read_bytes())
            assert (
                row["case"] == case
                and row["variant"] == variant
                and row["arm"] == "rgb"
            )
            from identity import digest

            assert all(
                digest(obs[k]) == row["reset"][k] for k in ["images", "proprio", "goal"]
            )
            rows.append((row, obs))
        for key in ("physics", "images", "proprio"):
            assert rows[0][0]["reset"][key] == rows[1][0]["reset"][key]
        assert rows[0][0]["reset"]["goal"] != rows[1][0]["reset"]["goal"]
        for row, obs in rows:
            target = row["goals"][0][0]
            if (
                not row["success"]
                or row["stop"]
                or row["wrong_move_over_10mm"]
                or row["violations"]
                or set(row["first_touch"]) != {target}
                or row["hold"] < 6
                or not all(row["final"][0][k] for k in ("met", "released", "at_rest"))
            ):
                exclusions.append(
                    dict(
                        seed=row["seed"],
                        variant=row["variant"],
                        stage="terminal",
                        reason=row["reason"],
                        steps=row["steps"],
                    )
                )
                continue
            yield (
                dict(
                    domain="tray",
                    seed=row["seed"],
                    size=(case.get("small_size", 30), 36)[row["variant"]],
                    reset=row["reset"]["physics"],
                    origin=case["origin"],
                    trajectory=row["applied_sha256"],
                ),
                obs,
                row["initial_xy"][target],
            )


def ridge_update(start, examples, alpha=1.0):
    # L2 penalty on the parameter update, with rehearsal residuals evaluated
    # at the pocket-only prior. Solve in the small example-space Gram matrix.
    x = np.concatenate(examples)
    residual = np.ones(len(x)) - x @ start
    return start + x.T @ np.linalg.solve(x @ x.T + alpha * np.eye(len(x)), residual)


def fit(run, shared, previous=None, new_cases=None):
    from fastener_goals.grounding import inventory
    from identity import tree
    from kit_choice import kit_models

    shutil.copy2(shared / "scale-fit-v1/stem.json", run / "stem.json")
    w = stem(run / "stem.json")
    exclusions, rows, examples = [], [], []
    rehearsal = list(new_examples(shared, previous, exclusions)) if previous else []
    for meta, obs, xy in [
        *old_examples(shared),
        *rehearsal,
        *new_examples(shared, run, exclusions, new_cases),
    ]:
        candidates, _ = inventory(obs, outlines=kit_models())
        distances = np.array([np.linalg.norm(c.xy - xy) for c in candidates])
        # Only assign an unambiguous offline source to a visible candidate.
        indexes = np.flatnonzero(distances < 0.028)
        if len(indexes) != 1 or len(candidates) < 2:
            exclusions.append(
                dict(**meta, stage="association", distances=distances.tolist())
            )
            continue
        target = indexes[0]
        x = features(obs, f"m{meta['size']}", candidates, w)
        examples.append(x[target] - np.delete(x, target, axis=0))
        rows.append(
            dict(**meta, candidates=len(x), distance_m=float(distances[target]))
        )
    old = [x for r, x in zip(rows, examples) if r["domain"] == "pocket"]
    assert old and len(examples) > len(old)
    prior = ridge_update(np.zeros(old[0].shape[1]), old)
    if previous:
        pin = json.loads(
            (Path(__file__).with_name("evidence") / "freeze.json").read_bytes()
        )["models"]["updated"]["sha256"]
        prior = np.asarray(
            checked(previous / "weights/updated/selector.json", pin)["coef"]
        )
        if not any(r["domain"] == "tray" and r["size"] == 24 for r in rows):
            raise ValueError("no demonstrated M24 tray label, next update not fitted")
    updated = ridge_update(prior, examples)
    report = dict(
        rows=rows,
        excluded=exclusions,
        parameters=len(prior),
        l2_change=float(np.linalg.norm(updated - prior)),
        models={},
    )
    for name, coef in [("old", prior), ("updated", updated)]:
        path = run / f"{name}.json"
        with path.open("x") as f:
            json.dump(dict(version=1, coef=coef.tolist()), f, separators=(",", ":"))
        reloaded = json.loads(path.read_bytes())["coef"]
        assert np.array_equal(coef, reloaded)
        report["models"][name] = dict(
            sha256=sha256(path.read_bytes()).hexdigest(),
            training_top1=sum(bool((x @ reloaded > 0).all()) for x in examples),
        )
        export(run, name, path)
    cases = development()
    assert not {c["seed"] for c in cases}.intersection({r["seed"] for r in rows})
    freeze = dict(
        cases=cases,
        arms={a: tree(run / "arms" / a) for a in ["prior", "rgb", "old", "updated"]},
        weights={a: tree(run / "weights" / a) for a in ["old", "updated"]},
        models=report["models"],
        prior_harness="785ce036d606b0a1c6498dcc0f044261c2a3a24e",
        stem=sha256((run / "stem.json").read_bytes()).hexdigest(),
    )
    for name, obj in [("fit", report), ("freeze", freeze)]:
        with (run / f"{name}.json").open("x") as f:
            json.dump(obj, f, indent=2)


if __name__ == "__main__":
    fit(Path(os.environ["DEX12_RUN"]), Path(os.environ["DEX12_SHARED"]))
