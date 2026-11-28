"""Run one native-engine terminal episode in its own participant process."""

import argparse
import json
import os
import sys
from pathlib import Path
from time import perf_counter

from .cases import development, spec, training


def execute(run, arm, case, variant, output, observer=None):
    src = run / "arms" / arm
    sys.path[:0] = [str(src), str(run / "harness")]
    import cv2
    from identity import tree
    from rc_engine.tasks.tabletop import TableTask, TabletopEnv
    from transfer_dispatch.policy import TransferDispatchPolicy
    from worker import ROOMS, simulate

    assert os.environ["RC_SAFETY_STOP"] == "enforce"
    freeze = json.loads((run / "harness/freeze.json").read_text())
    assert tree(os.environ["RC_WEIGHTS_DIR"]) == freeze["weights"]
    engine = Path(os.environ["RC_ENGINE_DIR"])
    assert (engine.parent / "PUBLISHED_FROM").read_text().strip() == freeze["pack"]
    if case["split"] == "development":
        frozen = json.loads((run / "freeze.json").read_text())
        assert tree(src) == frozen["arms"][arm] and case in frozen["cases"]
        if arm in frozen["weights"]:
            weights = run / "weights" / arm
            assert tree(weights) == frozen["weights"][arm]
            os.environ["RC_WEIGHTS_DIR"] = str(weights)
    trial = f"{arm}-{case['seed']}-{variant}"
    output.mkdir(parents=True, exist_ok=True)
    cv2.setNumThreads(1)
    start = perf_counter()
    policy = TransferDispatchPolicy()
    policy.load()
    loaded = perf_counter()
    env = (
        TabletopEnv(TableTask.from_pack(spec(case, variant)))
        if "xy" in case
        else TabletopEnv(case["family"])
    )
    if observer:
        observer(policy, env)
    packet = None
    call = policy.act

    def capture(obs):
        nonlocal packet
        if obs["step"] == 0:
            packet = obs.copy()
        return call(obs)

    policy.act = capture
    try:
        row = simulate(env, policy, ROOMS.index(case["room"]), case["seed"])
    finally:
        env.close()
    if case["split"] == "train":
        (output / f"{trial}.wire").write_text(json.dumps(packet))
    row.update(
        case=case,
        arm=arm,
        variant=variant,
        load_s=loaded - start,
        elapsed_s=perf_counter() - start,
    )
    if observer:
        return row
    with (output / f"{trial}.json").open("x") as f:
        json.dump(row, f, indent=2, allow_nan=False)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("split", choices=["train", "development"])
    cli.add_argument("arm")
    cli.add_argument("index", type=int)
    cli.add_argument("variant", type=int)
    args = cli.parse_args()
    run = Path(os.environ["DEX12_RUN"])
    cases = (
        training(Path(os.environ["DEX12_SHARED"]))
        if args.split == "train"
        else development()
    )
    execute(run, args.arm, cases[args.index], args.variant, run / args.split)
