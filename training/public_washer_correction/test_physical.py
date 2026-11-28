"""Integration test on the actual frozen head and two matched simulator forks."""

import base64
import json
import os
import unittest
from pathlib import Path

import numpy as np


@unittest.skipUnless(
    os.environ.get("WOUTPUT")
    and (Path(os.environ.get("WOUTPUT", ".")) / "frozen.json").exists(),
    "requires frozen physical experiment",
)
class AppliedActionTest(unittest.TestCase):
    def test_wrist_image_alone_changes_engine_applied_increment(self):
        from transfer_dispatch.policy import TransferDispatchPolicy

        from data_pipeline.sim import engine
        from training.public_washer_correction.controller import install
        from training.public_washer_correction.head import load_picker

        root = Path(os.environ["WOUTPUT"])
        src = root / "scripted/861401"
        matched = json.loads((src / "result.json").read_text())
        altered = (root / "scripted/861405/wrist.jpg").read_bytes()
        eng = engine.load()

        def step(replace):
            replacement = base64.b64encode(altered).decode()
            pick, head = load_picker(root, "flux")
            policy = TransferDispatchPolicy()
            policy.load()
            selected = {}

            def choose(sample):
                offset = pick(sample)
                selected.update(image=sample["sha256"], delta=offset.tolist())
                return offset

            install(policy, choose)
            env = eng.TabletopEnv("bolt_to_tray")
            try:
                env.configure_episode("three_view", 1200, None)
                env.render = True
                raw = env.reset(
                    matched["seed"],
                    options={"profile": "public", "room": matched["room"]},
                )
                while env.step_count <= matched["observation"]["step"]:
                    n = env.step_count
                    wire = dict(
                        eng.schema.encode_obs(env.spec, n, raw, 90),
                        episode_id="matched",
                    )
                    probe = n == matched["observation"]["step"]
                    if probe and replace:
                        wire["images"]["wrist"] = replacement
                    before = env.state_hash()
                    cmd = policy.act(wire)
                    actions = eng.schema.parse_action(cmd)
                    for i, row in enumerate(actions):
                        q = env.target.copy()
                        env.render = i + 1 == len(actions)
                        tr = env.step(row)
                        raw = tr.obs
                        if probe:
                            return dict(
                                head=head,
                                prior_state=before,
                                step=n,
                                applied=(env.target - q).tolist(),
                                proposed=row.values,
                                **selected,
                            )
                self.fail("missed decision step")
            finally:
                env.close()

        original, replaced = step(False), step(True)
        self.assertEqual(original["prior_state"], replaced["prior_state"])
        self.assertEqual(original["head"], replaced["head"])
        self.assertNotEqual(original["image"], replaced["image"])
        difference = float(
            np.max(np.abs(np.subtract(replaced["applied"], original["applied"])))
        )
        self.assertGreater(difference, 1e-5)
        report = dict(
            original=original, replaced=replaced, max_applied_change_rad=difference
        )
        (root / "wrist-intervention.json").write_text(
            json.dumps(report, indent=2, default=lambda x: x.tolist())
        )
