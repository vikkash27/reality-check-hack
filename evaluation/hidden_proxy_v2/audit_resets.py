"""Blind local reset-only collision audit. No policy, step, outcome or B observation is saved."""

import hashlib
import json
import sys
from pathlib import Path

from rc_engine.tasks.tabletop import TableTask, TabletopEnv
from worker import partial_start


def run(custody):
    by_split = {}
    for split in ("A", "B"):
        path = custody / (split + ".json")
        manifest = json.loads(path.read_text())
        commitments = json.loads(
            Path(__file__).with_name("commitments.json").read_text()
        )
        assert (
            hashlib.sha256(path.read_bytes()).hexdigest()
            == commitments[split]["manifest_sha256"]
        )
        by_split[split] = []
        for parent in manifest["parents"]:
            case = parent["cases"][0]
            env = TabletopEnv(TableTask.from_pack(case["spec"]))
            try:
                env.configure_episode("three_view", 1200, None)
                env.render = False
                env.reset(
                    parent["seed"],
                    options={"profile": "public", "room": parent["room"]},
                )
                if parent["family"] == "partial":
                    partial_start(env)
                by_split[split].append(env.state_hash())
            finally:
                env.close()
        assert len(set(by_split[split])) == 16
    assert len(set(by_split["A"] + by_split["B"])) == 32
    (custody / "native_reset_fingerprints.json").write_text(json.dumps(by_split))


if __name__ == "__main__":
    run(Path(sys.argv[1]))
