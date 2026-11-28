"""Physically instantiate the case bank and retain one replayable evidence row per case."""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import sys
import time
from collections import Counter
from dataclasses import asdict
from pathlib import Path

import numpy as np

from data_pipeline.sim.engine import provenance

from .catalog import VERSION, cases, layout
from .world import CAMERAS, HOLD, TransferWorld

PROBE = ((0.014, 0, 0, 0, 0, 0, 1.0), (0, 0, 0, 0, 0, 0.012, 0.76), (0, 0, 0, 0, 0, 0, 1.0))


def digest(data):
    return hashlib.sha256(data).hexdigest()


def line(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False)


def state_digest(world):
    return digest(
        np.concatenate([world.data.qpos, world.data.qvel, world.target]).astype("<f8").tobytes()
    )


def check(test, description):
    if not test:
        raise ValueError(description)


def assignment_checks(bank):
    ids = {c.case_id for c in bank}
    check(len(ids) == len(bank) and len({c.seed for c in bank}) == len(bank), "duplicate seed or case")
    for attribute in ("family", "shape"):
        seen = {}
        for c in bank:
            check(
                seen.setdefault(getattr(c, attribute), c.split) == c.split,
                f"split overlap for {attribute}",
            )
    for c in bank:
        if c.source != "team":
            continue
        scene = layout(c)
        check(
            all(
                np.isfinite(g.target).all() and 0.35 < g.target[0] < 0.95 and abs(g.target[1]) < 0.4
                for g in scene.goals
            ),
            "goal outside tabletop bounds",
        )
        names = {obj.name for obj in scene.items}
        supports = {f.name for f in scene.fixtures} | names
        check(all(g.object in names and g.support in supports for g in scene.goals), "unknown goal ID")
        for a, obj in enumerate(scene.items):
            for other in scene.items[a + 1 :]:
                check(
                    np.linalg.norm(np.subtract(obj.position, other.position)[:2]) > 0.083,
                    "overlapping start footprints",
                )


def first_visible_body(world, role, object_name):
    camera = world.data.camera(role)
    direction = world.data.body(object_name).xpos - camera.xpos
    direction /= np.linalg.norm(direction)
    hit = np.full(1, -1, dtype=np.int32)
    world.mj.mj_ray(world.model, world.data, camera.xpos, direction, None, True, -1, hit)
    return world.model.body(world.model.geom_bodyid[hit[0]]).name if hit[0] >= 0 else None


def staged_finish(world):
    """Measure support and score of a teacher-staged finish. No controller gets credit for this."""
    w = world
    for goal in w._scene.goals:
        source = w.goal_data.joint(goal.object + "_free").qpos
        w.data.joint(goal.object + "_free").qpos[:] = source
        w.data.joint(goal.object + "_free").qvel[:] = 0.0
        w.mj.mj_forward(w.model, w.data)
        for _ in range(HOLD + 3):
            score = w.step((0, 0, 0, 0, 0, 0, 1))
            if score["done"]:
                check(score["success"], f"staged finish ended early: {score}")
                return score
    raise ValueError(f"staged released goal failed: {w.score()}")


def run_case(w, output, views):
    w.reset()
    case = w.case
    start = w.teacher_scene()
    check(len(start["objects"]) >= len(start["goals"]) > 0, "empty scene")
    check(not w.score()["success"], "already solved at reset")
    start_hash = state_digest(w)
    row = {
        "case": asdict(case),
        "instruction": w.instruction,
        "initial_scene": start,
        "state_start": start_hash,
    }
    if case.source == "team":
        row["layout"] = asdict(w._scene)
        locked = int(w.model.body("item0").mocapid[0]) >= 0
        check(locked != case.feasible, "feasibility flag and physical anchor disagree")
        # Nobody begins below the table or displaced by a spawn collision during settling.
        for obj in w._scene.items:
            actual = np.array(start["objects"][obj.name]["position"])
            check(np.linalg.norm(actual - obj.position) < 0.006, f"unsound spawn: {obj.name}")
    if case.family == "occluded_retrieval":
        sightlines = {cam: first_visible_body(w, cam, "item0") for cam in CAMERAS}
        check(
            sightlines["right"] == "screen" and "item0" in sightlines.values(),
            f"screen must hide the centre from the right and leave another view: {sightlines}",
        )
        row["line_of_sight_to_object_centre"] = sightlines
    if views:
        directory = output / "views" / case.case_id
        w.export_views(directory)
        paths = [directory / f"{prefix}{cam}.jpg" for prefix in ("", "goal-") for cam in CAMERAS]
        from PIL import Image

        for path in paths:
            with Image.open(path) as im:
                check(im.size == (w.width, w.height) and im.mode == "RGB", "invalid JPEG")
                check(np.std(np.asarray(im)) > 2.0, "blank camera")
        hashes = {p.name: digest(p.read_bytes()) for p in paths}
        check(len(set(hashes.values())) >= 4, "identical views or static goal")
        row["jpeg_sha256"] = hashes
    time0 = w.data.time
    before = w.data.qpos[:6].copy()
    for action in PROBE:
        outcome = w.step(action)
        check(not outcome["done"], f"probe ended early: {outcome}")
    check(abs(w.data.time - time0 - 0.05 * len(PROBE)) < 1e-8, "control rate mismatch")
    check(
        np.isfinite(w.data.qpos).all() and np.isfinite(w.data.qvel).all(),
        "nonfinite after physical step",
    )
    check(np.linalg.norm(w.data.qpos[:6] - before) > 0.001, "probe did not move arm")
    check(not np.any(w.data.warning.number), "MuJoCo dynamics warning")
    check(not w.score()["success"], "probe unexpectedly solved case")
    row.update(
        state_after_probe=state_digest(w),
        probe_score=w.score(),
        probe_seconds=round(w.data.time - time0, 4),
    )
    if case.source == "team" and case.feasible:
        row["staged_finish"] = staged_finish(w)
    elif not case.feasible:
        bid = w.model.body("item0").id
        check(
            np.array_equal(w.data.xpos[bid], np.array(start["objects"]["item0"]["position"])),
            "anchored object moved",
        )
        row["infeasible_reason"] = "required item0 is physically anchored at its start"
    return row


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--engine-dir", type=Path)
    parser.add_argument("--views", choices=("all", "sample", "none"), default="all")
    args = parser.parse_args(argv)
    out = args.output
    out.mkdir(parents=True, exist_ok=False)
    bank = cases()
    assignment_checks(bank)
    seen, rows, errors = set(), [], []
    began = time.monotonic()
    runtime = None
    for case in bank:
        try:
            with TransferWorld(case, args.engine_dir) as w:
                if runtime is None:
                    runtime = provenance(w.eng)
                row = run_case(
                    w, out, args.views == "all" or (args.views == "sample" and case.family not in seen)
                )
            rows.append(row)
        except (ValueError, RuntimeError, OSError) as exc:
            errors.append({"case": case.case_id, "error": repr(exc)})
            print(errors[-1], file=sys.stderr, flush=True)
        seen.add(case.family)
    manifest = out / "manifest.jsonl"
    manifest.write_text("".join(line(row) + "\n" for row in rows))
    source_dir = Path(__file__).parent
    source_hashes = {p.name: digest(p.read_bytes()) for p in sorted(source_dir.glob("*.py"))}

    def counts(key):
        return dict(sorted(Counter(row["case"][key] for row in rows).items()))

    report = {
        "version": VERSION,
        "attempted": len(bank),
        "passed": len(rows),
        "failures": errors,
        "by_split": counts("split"),
        "by_family": counts("family"),
        "by_source": counts("source"),
        "expected_feasible": sum(r["case"]["feasible"] for r in rows),
        "physically_anchored": sum(not r["case"]["feasible"] for r in rows),
        "staged_feasible_team_finishes": sum("staged_finish" in r for r in rows),
        "physical_control_probe_steps": sum(r["probe_score"]["steps"] for r in rows),
        "probe_action_rows": PROBE,
        "jpeg_files": sum(len(r.get("jpeg_sha256", {})) for r in rows),
        "manipulation_policy_rollouts": 0,
        "manifest_sha256": digest(manifest.read_bytes()),
        "source_sha256": source_hashes,
        "runtime": runtime,
        "machine": platform.machine(),
        "elapsed_seconds": round(time.monotonic() - began, 3),
    }
    (out / "coverage.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(
        json.dumps(
            {
                k: v
                for k, v in report.items()
                if k not in {"runtime", "source_sha256", "failures", "by_family"}
            }
        )
    )
    return int(bool(errors))


if __name__ == "__main__":
    sys.exit(main())
