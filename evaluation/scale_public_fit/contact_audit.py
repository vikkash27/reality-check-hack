"""Instrument frozen Mac rollouts without feeding contacts, part poses or scores to the policy."""

import argparse
import base64
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import gzip
import json
from pathlib import Path
import sys

import numpy as np

from . import runner


def audit(job):
    case, fit, prior, out, loader, capture = job
    pictures = out / str(case["seed"])
    if capture:
        pictures.mkdir(exist_ok=True)
    sys.path.insert(0, str(loader))
    from scale_public import protocol

    original_stock = protocol.stock
    mod = original_stock()
    make_env = mod.make_env
    runtime = mod.runtime
    state = {"phase": "reset"}
    records = []

    def observed_runtime():
        eng, cls = runtime()

        class Observed(cls):
            def act(self, obs):
                actions = super().act(obs)
                diag = self.diagnostics()
                state["phase"] = str(diag.get("stage", diag.get("route", "unknown")))
                return actions

        return eng, Observed

    def observed_env(eng, case):
        env = make_env(eng, case)
        reset, step = env.reset, env.step

        def capture_views(observation):
            packet = eng.schema.encode_obs(env.spec, env.step_count, observation, 90)
            for role, b64 in packet["images"].items():
                (pictures / f"{env.step_count:04}-{role}.jpg").write_bytes(
                    base64.b64decode(b64)
                )

        def new_reset(*args, **kwargs):
            result = reset(*args, **kwargs)
            if capture:
                capture_views(result)
            state["start"] = {n: env.part_pose(n)[0].copy() for n in env.part_body}
            state["pads"] = {
                i: ("left" if "left_pad" in env.model.geom(i).name else "right")
                for i in range(env.model.ngeom)
                if (env.model.geom(i).name or "").endswith(("left_pad1", "right_pad1"))
            }
            if set(state["pads"].values()) != {"left", "right"}:
                raise ValueError("missing finger pad mapping")
            state["goals"] = [g.part for g in env.task.goals]
            return result

        def new_step(cmd):
            camera_step = capture and (env.step_count + 1) % 4 == 0
            if camera_step:
                env.render = True
            result = step(cmd)
            if camera_step:
                capture_views(result.obs)
            contacts = defaultdict(set)
            for c in env.data.contact[: env.data.ncon]:
                if c.dist > 0:
                    continue
                for a, b in (
                    (int(c.geom1), int(c.geom2)),
                    (int(c.geom2), int(c.geom1)),
                ):
                    if a in state["pads"] and b in env._geom_part:
                        contacts[env._geom_part[b]].add(state["pads"][a])
            goals = {}
            for g in env.last_eval.goals:
                name = g.goal.part
                xyz = env.part_pose(name)[0]
                goals[name] = dict(
                    gain=float(xyz[2] - state["start"][name][2]),
                    dist=float(g.distance),
                    pose=bool(g.pose_ok),
                    released=bool(g.released),
                    rest=bool(g.at_rest),
                    met=bool(g.met),
                )
            records.append(
                dict(
                    step=int(env.step_count),
                    phase=state["phase"],
                    grip=float(cmd.gripper),
                    measured_gripper=float(result.obs.gripper),
                    pads={n: sorted(sides) for n, sides in contacts.items()},
                    goals=goals,
                )
            )
            return result

        env.reset = new_reset
        env.step = new_step
        return env

    mod.runtime = observed_runtime
    mod.make_env = observed_env
    protocol.stock = lambda: mod
    try:
        runner.trial((case, "flux", fit, out, loader))
    finally:
        mod.runtime = runtime
        mod.make_env = make_env
        protocol.stock = original_stock
    name = f"{case['seed']}-flux.json"
    new = json.loads((out / name).read_bytes())
    orig = json.loads((prior / name).read_bytes())
    for key in (
        "initial_hash",
        "reset_camera_sha256",
        "applied_sha256",
        "terminal_hash",
        "steps",
        "score",
        "success",
        "protective_stop",
    ):
        if new[key] != orig[key]:
            raise ValueError("frozen replay diverged " + key)
    report = dict(
        seed=case["seed"],
        task=case["task"],
        state_hash=orig["initial_hash"],
        applied_sha256=orig["applied_sha256"],
        terminal_hash=orig["terminal_hash"],
        goals={},
        stage_changes=[],
    )
    for r in records:
        if not report["stage_changes"] or r["phase"] != report["stage_changes"][-1][1]:
            report["stage_changes"].append([r["step"], r["phase"]])
    for n in state["goals"]:

        def first(test):
            return next((r["step"] for r in records if test(r)), None)

        touched = first(lambda r: n in r["pads"])
        both = first(lambda r: len(r["pads"].get(n, [])) == 2)
        lift = first(lambda r: r["goals"][n]["gain"] >= 0.01 and n in r["pads"])
        raised = first(lambda r: r["goals"][n]["gain"] >= 0.055 and n in r["pads"])
        release = first(
            lambda r: touched and r["step"] > touched and r["goals"][n]["released"]
        )
        maximum = max(records, key=lambda r: r["goals"][n]["gain"])
        report["goals"][n] = dict(
            first_pad=touched,
            first_two_pads=both,
            pad_steps=sum(n in r["pads"] for r in records),
            bilateral_steps=sum(len(r["pads"].get(n, [])) == 2 for r in records),
            first_contact_lift_10mm=lift,
            first_contact_lift_55mm=raised,
            first_release_after_contact=release,
            max_z_gain_mm=1000 * maximum["goals"][n]["gain"],
            max_z_step=maximum["step"],
            min_goal_distance_mm=1000 * min(r["goals"][n]["dist"] for r in records),
            first_pose_ok=first(lambda r: r["goals"][n]["pose"]),
            first_released_in_pose=first(
                lambda r: r["goals"][n]["pose"] and r["goals"][n]["released"]
            ),
            first_goal_met=first(lambda r: r["goals"][n]["met"]),
        )
    with gzip.open(out / f"{case['seed']}-contacts.jsonl.gz", "wt") as f:
        for r in records:
            f.write(json.dumps(r, separators=(",", ":")) + "\n")
    (out / f"{case['seed']}-diagnosis.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("fit", "prior", "out", "loader"):
        p.add_argument(k, type=Path)
    p.add_argument("--capture", action="store_true")
    a = p.parse_args()
    a.out.mkdir(exist_ok=True, parents=True)
    with ProcessPoolExecutor(2) as pool:
        list(
            pool.map(
                audit,
                [
                    (r, a.fit, a.prior, a.out, a.loader, a.capture)
                    for r in runner.cases("development")
                ],
            )
        )
