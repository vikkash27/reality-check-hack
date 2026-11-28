"""Diagnostic only. Replay native commands until the guard changes the trajectory.

Stop at handback. A stored command on the original trajectory is not a model
prediction from the repaired state. This script cannot serve as a policy.
"""
import argparse
import gzip
import hashlib
import json
from pathlib import Path

from rc_engine import schema
from rc_engine.tasks.tabletop import TabletopEnv
from parameters import load_parameters
from guard import AcquisitionGuard
from rollout import PROTOCOL, contacts


class EndPrefix(Exception):
    pass


class CommandArchive:
    def __init__(self, folder):
        self.trace = json.loads(gzip.decompress((folder / "trace.json.gz").read_bytes()))
        self.starts = iter(json.loads((folder / "starts.json").read_text()) + [len(self.trace)])
        self.cursor = next(self.starts)

    def act(self, obs):
        if self.cursor != obs["step"] or self.cursor >= len(self.trace):
            raise EndPrefix
        stop = next(self.starts)
        rows = [r["sent"] for r in self.trace[self.cursor:stop]]
        self.cursor = stop
        return {"type": "action_chunk", "actions": [
            {"type": "joint_delta", "values": row[:6], "gripper": row[6]} for row in rows]}


def run(seed, folder, guarded):
    archive = CommandArchive(folder)
    actor = AcquisitionGuard(archive, load_parameters()) if guarded else archive
    env = TabletopEnv(PROTOCOL["scenario"])
    env.configure_episode("three_view", PROTOCOL["max_steps"], None)
    step, peak, first_close, first_block = 0, 0., None, None
    stages = []
    first_pad = None
    why = "step_limit"
    try:
        raw = env.reset(seed, {"profile": PROTOCOL["profile"]})
        reset = env.state_hash()
        part = env.task.goals[0].part
        z0 = env.part_pose(part)[0][2]
        while step < PROTOCOL["max_steps"]:
            obs = dict(schema.encode_obs(env.spec, step, raw, 90), episode_id="prefix")
            obs.pop("task_id", None)
            try:
                wire = actor.act(obs)
            except EndPrefix:
                why = "fresh_prediction_required"
                break
            phase = getattr(actor, "stage", "archive")
            if not stages or stages[-1][1] != phase:
                stages.append([step, phase])
            if phase == "abstain":
                why = actor.reason
                break
            if getattr(actor, "source", None) == "geometry" and actor.proposed_close and first_block is None:
                first_block = step
            actions = schema.parse_action(wire)
            for j, action in enumerate(actions):
                env.render = j == len(actions)-1
                result = env.step(action)
                raw = result.obs
                pads = [n for n in contacts(env, part) if "pad" in n]
                if action.gripper < .5 and first_close is None:
                    first_close = [step, float(action.gripper), float(raw.gripper)]
                if pads:
                    if first_pad is None:
                        first_pad = [step, pads]
                    peak = max(peak, env.part_pose(part)[0][2] - z0)
                step += 1
                if result.done:
                    why = "placed" if result.success else ("protective_stop" if env.protective_stop else "step_limit")
                    break
            if result.done:
                break
        return dict(seed=seed, guarded=guarded, steps=step, reset=reset, end=why, first_pad=first_pad,
                    first_block=first_block, first_close=first_close, max_pad_lift_mm=round(1000*peak,2),
                    phases=stages, stop=env.protective_stop,
                    archived_trace_sha256=hashlib.sha256((folder/"trace.json.gz").read_bytes()).hexdigest())
    finally:
        env.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("archives", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    rows = [run(s, args.archives / str(s), guarded)
            for s in PROTOCOL["diagnostic"] for guarded in [False, True]]
    args.output.write_text(json.dumps(rows, indent=2) + "\n")
