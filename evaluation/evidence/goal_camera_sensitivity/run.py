"""Pair a camera registration stress test against the same JPEG round-trip control."""
import argparse
import base64
import hashlib
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

from data_pipeline.sim import engine
from evaluation.challengers.combined.export import export
from evaluation.challengers.fixture.benchmark import trial
from evaluation.challengers.hybrid.export import DEFAULT_RELEASE


class GoalCameraTrial:
    """Change only the recorded goal wrist image, once per episode."""

    def __init__(self, policy, condition):
        self.policy = policy
        self.condition = condition
        self.goal = None

    def act(self, packet):
        if self.goal is None:
            import cv2
            import numpy as np

            encoded = packet["goal"]["wrist"]
            image = cv2.imdecode(np.frombuffer(base64.b64decode(encoded), dtype=np.uint8), cv2.IMREAD_COLOR)
            if self.condition == "offset":
                matrix = np.float32([[1, 0, 16], [0, 1, -8]])
                image = cv2.warpAffine(image, matrix, (image.shape[1], image.shape[0]), borderMode=cv2.BORDER_REFLECT_101)
            elif self.condition == "dim":
                image = (image.astype(np.float32) * 0.60).astype(np.uint8)
            ok, jpeg = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 90])
            if not ok:
                raise ValueError("Could not encode goal camera")
            self.goal = dict(packet["goal"], wrist=base64.b64encode(jpeg).decode("ascii"))
        return self.policy.act(dict(packet, goal=self.goal, task_id="anonymous", episode_id="episode"))

    def diagnostics(self):
        return self.policy.diagnostics()


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("task", choices=["bolt_to_tray", "bolt_and_nut_to_fixture"])
    cli.add_argument("condition", choices=["control", "offset", "dim"])
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    if args.output.exists():
        cli.error("Choose a fresh output")
    eng = engine.load()
    os.environ["RC_WEIGHTS_DIR"] = str(DEFAULT_RELEASE / "weights")
    with TemporaryDirectory() as tmp:
        stage = export(Path(tmp)/"src", washer_release=True)
        sys.path.insert(0, str(stage))
        from combined.policy import CombinedPolicy

        env = eng.TabletopEnv(args.task)
        rows = []
        try:
            for seed in (823400, 823401, 823402, 823403, 823404, 823405):
                policy = CombinedPolicy()
                policy.load()
                measured = trial(eng, env, GoalCameraTrial(policy, args.condition), seed, 1200)
                rows.append({key: measured[key] for key in ("seed","instruction","steps","success","score","initial_state_hash","action_sha256","first_met_at_chunk_end")})
        finally:
            env.close()
        sources = {str(f.relative_to(stage)): hashlib.sha256(f.read_bytes()).hexdigest() for f in sorted(stage.rglob("*.py"))}
        with args.output.open("x") as stream:
            json.dump(dict(task=args.task,condition=args.condition,engine=engine.provenance(eng),sources=sources,episodes=rows),stream,indent=2)
            stream.write("\n")


if __name__ == "__main__":
    main()
