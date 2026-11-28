"""Serve the private Mac-physics bridge over the sandbox's authenticated standard IO."""

import json
import sys
import time
from pathlib import Path


def serve(weights, adapter, expected):
    from training.transfer_fit import load
    from training.transfer_fit_policy import TransferPolicy

    recipe = json.loads((adapter / "export.json").read_bytes())
    if recipe["sha256"] != expected:
        raise ValueError("wrong trained native adapter")
    policy = TransferPolicy()
    policy.model = load(weights, recipe, adapter)
    goals = {}
    print("REPLY " + json.dumps(dict(ready=True)), flush=True)
    for line in sys.stdin:
        packet = json.loads(line)
        key = packet.pop("goal_key")
        if "goal" in packet:
            goals[key] = packet["goal"]
        else:
            packet["goal"] = goals[key]
        tick = time.monotonic()
        action = policy.act(packet)
        reply = dict(
            action=[[*r["values"], r["gripper"]] for r in action["actions"][:6]],
            inference_s=time.monotonic() - tick,
        )
        print("REPLY " + json.dumps(reply), flush=True)


if __name__ == "__main__":
    serve(Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3])
