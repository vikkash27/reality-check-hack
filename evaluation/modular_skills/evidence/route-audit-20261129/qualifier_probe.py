"""Probe explicit unrecognised-size handling with a public practice observation."""
import argparse
import json
from pathlib import Path
import sys

from evaluation.modular_skills import coverage
from data_pipeline.sim import engine


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--engine", required=True, type=Path)
    cli.add_argument("--source", required=True, type=Path)
    cli.add_argument("--weights", required=True, type=Path)
    cli.add_argument("--sdk-path", required=True, type=Path)
    args = cli.parse_args()
    import os

    os.environ["RC_WEIGHTS_DIR"] = str(args.weights)
    os.environ.pop("RC_HYBRID_PLAN_REPLAY", None)
    os.environ["RC_RENDER_OFFSAMPLES"] = "0"
    eng = engine.load(args.engine)
    from rc_engine.tasks import builtin_catalog

    sys.path[0:0] = [str(args.source), str(args.sdk_path)]
    from fixture.intent import route_instruction
    from transfer_dispatch.policy import TransferDispatchPolicy
    import cv2

    cv2.setNumThreads(1)
    task, seed = "bolt_and_nut_to_fixture", 900000
    env = builtin_catalog().make(task)
    try:
        env.configure_episode("three_view", 1200, None)
        obs = env.reset(seed, options={"profile": "public"})
        wire = coverage.policy_packet(eng.schema.encode_obs(env.spec, 0, obs, coverage.JPEG_QUALITY))
        target_parts = [env.task.part(goal.part).part.part_id for goal in env.task.goals]
        tested = []
        for text in ("Seat the nut in its matching hex pocket.", "Seat the M42 nut in its matching hex pocket.",
                     "Seat the M24 nut in its matching hex pocket.", "Seat the M30 nut in its matching hex pocket."):
            policy = TransferDispatchPolicy()
            policy.load()
            result = policy.act(dict(wire, instruction=text))
            p = route_instruction(text)
            tested.append(dict(instruction=text, typed_route=[(s.part.value, s.selector.value, s.seat.value)
                                                                 for s in p.steps], typed_reason=p.reason,
                               diagnostics=policy.diagnostics(), response_first_action=result["actions"][0],
                               response_action_count=len(result["actions"])))
        print(json.dumps(dict(task=task, seed=seed, initial_state_sha256=env.state_hash(),
                              unmodified_instruction=wire["instruction"], goal_parts=target_parts, probes=tested),
                         indent=2, allow_nan=False))
    finally:
        env.close()


if __name__ == "__main__":
    main()
