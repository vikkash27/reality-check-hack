"""Replay one scored reference into public camera/proprio inputs paired with next action chunks."""
import argparse
from base64 import b64decode
import gzip
import hashlib
import json
from pathlib import Path

from data_pipeline.sim import engine
from data_pipeline.sim.replay import CAMERAS, wire_action


def render(trajectory, destination):
    destination.mkdir(parents=True, exist_ok=False)
    source = trajectory.read_bytes()
    if trajectory.suffix == ".gz":
        source = gzip.decompress(source)
    trace = json.loads(source)
    actions = trace["requested"]
    eng = engine.load()
    env = eng.TabletopEnv(trace["task"])
    try:
        env.configure_episode("three_view", 1200, None)
        env.render = True
        obs = env.reset(trace["seed"], {"profile":"public"})
        for folder in ("wrist", "left", "right", "goal"):
            (destination / folder).mkdir()
        samples = 0
        with (destination / "decisions.jsonl").open("w") as stream:
            for step, row in enumerate(actions):
                if step % 6 == 0:
                    wire = eng.schema.encode_obs(env.spec, step, obs, 90)
                    for camera in CAMERAS:
                        location = f"{camera}/{step:04}.jpg"
                        (destination / location).write_bytes(b64decode(wire["images"][camera]))
                        wire["images"][camera] = location
                        location = f"goal/{camera}.jpg"
                        if step == 0:
                            (destination / location).write_bytes(b64decode(wire["goal"][camera]))
                        wire["goal"][camera] = location
                    # Match wire decision inputs to the exact six following teacher commands.
                    public = {k:wire[k] for k in ("schema_version","task_id","instruction","step","proprio","images","goal")}
                    stream.write(json.dumps({"observation":public,"action_chunk":actions[step:step+6]})+"\n")
                    samples += 1
                env.render = (step + 1) % 6 == 0
                action, = eng.schema.parse_action(wire_action(row))
                result = env.step(action)
                if env.state_hash() != trace["state_hashes"][step]:
                    raise ValueError(f"Rendered replay diverged on physics step {step+1}")
                obs = result.obs
        if not result.done or not result.success or env.step_count != len(actions):
            raise ValueError("Rendered public replay did not reproduce completion")
        report = dict(task=trace["task"],seed=trace["seed"],order=trace["order"],frames_per_view=samples,
                      goal_views=3,frequency="each sixth control step",actions=env.step_count,
                      source_uncompressed_sha256=hashlib.sha256(source).hexdigest(),all_state_hashes_match=True,
                      official_score=result.score,official_success=result.success,decoys_clear=env.last_eval.decoys_clear,
                      hold_steps=env.hold,views=list(CAMERAS))
        (destination/"capture.json").write_text(json.dumps(report,indent=2)+"\n")
        print(json.dumps(report))
    finally:
        env.close()


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trajectory",type=Path)
    parser.add_argument("destination",type=Path)
    args=parser.parse_args()
    render(args.trajectory,args.destination)
