"""Observe actual parser/ranker/IK calls in frozen participants; verify physical replay."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
from .cases import development
from .roll import execute


def audit(run, arm, index, v):
    case = development()[index]
    name = f"{arm}-{case['seed']}-{v}.json"
    original = json.loads((run / "development" / name).read_bytes())
    events = []
    movements = {"first_applied_joint_tick": None}

    def observe(policy, env):
        act, step = policy.act, env.step

        def trace(frame, event, result):
            if event != "return":
                return
            module = frame.f_globals.get("__name__")
            func = frame.f_code.co_name
            if (module, func) in {
                ("tray_choice", "tray_selector"),
                ("kit_choice", "request"),
            } and result:
                events.append(dict(parser=func, recognized=result))
            elif (
                (module, func) == ("hybrid.planner", "plan_instruction")
                and result
                and result.skills
            ):
                events.append(
                    dict(parser=func, recognized=[s.value for s in result.skills])
                )
            elif (module, func) in {
                ("kit_choice", "choose"),
                ("incremental_selector", "select"),
            }:
                events.append(
                    dict(
                        selector=module + "." + func,
                        tick=env.step_count,
                        source_xy=None if result is None else result.xy.tolist(),
                    )
                )
            elif (module, func) == ("fastener_goals.policy", "reset_constraint"):
                p = frame.f_locals["placement"]
                events.append(
                    dict(
                        executor=type(frame.f_locals["self"]).__name__,
                        seat=p.seat,
                        source_xy=p.part["xy"].tolist(),
                        tick=env.step_count,
                    )
                )

        def traced_act(obs):
            if obs["step"]:
                return act(obs)
            sys.setprofile(trace)
            try:
                return act(obs)
            finally:
                sys.setprofile(None)

        def traced_step(action):
            initial = env.target.copy()
            result = step(action)
            if movements["first_applied_joint_tick"] is None and np.any(
                abs(env.target - initial) > 1e-12
            ):
                movements["first_applied_joint_tick"] = env.step_count
            return result

        policy.act, env.step = traced_act, traced_step

    row = execute(run, arm, case, v, run / "trace", observe)
    for k in [
        "applied_sha256",
        "reset",
        "success",
        "steps",
        "stop",
        "final",
        "first_touch",
        "max_move_mm",
        "plan",
        "reason",
    ]:
        if original[k] != row[k]:
            raise ValueError(f"{name}: replay mismatch for {k}")
    parsers = [e for e in events if "recognized" in e]
    selectors = [e for e in events if "selector" in e]
    target = row["goals"][0][0]
    if row["success"]:
        outcome = "completed"
    elif not parsers:
        outcome = "instruction_unrecognised"
    elif not selectors and not row["plan"]:
        outcome = "held_before_selector"
    elif not row["plan"]:
        outcome = "no_confirmed_source"
    elif row["plan"][0]["nearest"] != target:
        outcome = "selected_wrong_source"
    elif target not in row["first_touch"]:
        outcome = "correct_source_no_pad_contact"
    else:
        outcome = "contact_without_completion"
    record = dict(
        arm=arm,
        seed=case["seed"],
        variant=v,
        instruction=row["instruction"],
        events=events,
        recognized=bool(parsers),
        outcome=outcome,
        reason=row["reason"],
        terminal_contact=row["first_touch"],
        matched_applied_sha256=row["applied_sha256"],
        **movements,
    )
    with (run / "trace" / name).open("x") as f:
        json.dump(record, f, indent=2)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("case", nargs="*")
    cli.add_argument("--workers", type=int, default=4)
    args = cli.parse_args()
    run = Path(os.environ["DEX12_RUN"])
    if args.case:
        arm, i, v = args.case
        audit(run, arm, int(i), int(v))
    else:
        jobs = [
            [sys.executable, "-m", __spec__.name, arm, str(i), str(v)]
            for i, c in enumerate(development())
            for arm in ("prior", "old", "updated", "rgb")
            for v in range(2 if "xy" in c else 1)
        ]
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            list(pool.map(subprocess.check_call, jobs))
