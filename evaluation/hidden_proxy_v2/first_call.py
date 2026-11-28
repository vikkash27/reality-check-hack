"""Post-A native first-call diagnosis. No control step and no confirmation data."""

import importlib
import json
import sys
from pathlib import Path

from identity import digest, tree
from rc_engine import schema
from rc_engine.tasks.tabletop import TableTask, TabletopEnv
from worker import partial_start


def run(custody, arm):
    source = custody / "arms" / arm
    pins = json.loads(Path(__file__).with_name("pins.json").read_text())
    assert tree(source) == pins["arms"][arm]
    sys.path.insert(0, str(source))
    module, name = json.loads((source / "manifest.json").read_text())[
        "entry_point"
    ].split(":")
    cls = getattr(importlib.import_module(module), name)
    bank = json.loads((custody / "A.json").read_text())
    out = []
    for p, parent in enumerate(bank["parents"]):
        for v, case in enumerate(parent["cases"]):
            env = TabletopEnv(TableTask.from_pack(case["spec"]))
            try:
                env.configure_episode("three_view", 1200, None)
                env.render = True
                raw = env.reset(
                    parent["seed"],
                    options={"profile": "public", "room": parent["room"]},
                )
                if parent["family"] == "partial":
                    raw = partial_start(env)
                wire = schema.encode_obs(env.spec, 0, raw, 90)
                wire.update(episode_id=case["episode_id"], task_id="1")
                chunks = []
                for packet in (
                    wire,
                    {
                        k: val
                        for k, val in wire.items()
                        if k not in {"task_id", "schema_version"}
                    },
                ):
                    policy = cls()
                    policy.load()
                    chunks.append(digest(policy.act(packet)))
                    diag = policy.diagnostics()
                assert len(set(chunks)) == 1
                out.append(
                    {
                        "p": p,
                        "v": v,
                        "arm": arm,
                        "first_response": chunks[0],
                        "reason": diag.get("reason"),
                        "grounding": diag.get("grounding_reason"),
                        "stage": diag.get("stage"),
                    }
                )
            finally:
                env.close()
    return out


if __name__ == "__main__":
    print(json.dumps(run(Path(sys.argv[1]), sys.argv[2]), indent=2))
