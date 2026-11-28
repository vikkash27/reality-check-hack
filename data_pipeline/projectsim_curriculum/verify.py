"""Replay every staged action from its seed; verify image headers, journal timing and native score."""
import argparse
import base64
import gzip
import io
import json
import os
from pathlib import Path

import numpy as np
from PIL import Image

from data_pipeline.sim import engine
from .assets import sha
from .panel import SEEDS, SPLIT, pose, task_for


def validate_views(views):
    if set(views) != {"wrist", "left", "right"}:
        raise ValueError("Wrong camera set")
    for encoded in views.values():
        with Image.open(io.BytesIO(base64.b64decode(encoded, validate=True))) as img:
            if img.size != (640, 360) or img.format != "JPEG" or img.mode != "RGB":
                raise ValueError("Wrong image format")
            img.load()


def replay(eng, tt, row, asset, assets, folder):
    journal = folder / row["journal"]
    if sha(journal) != row["journal_sha256"]:
        raise ValueError("Journal checksum mismatch")
    env = eng.TabletopEnv(task_for(tt, asset, assets))
    try:
        env.configure_episode("three_view", 1200, None)
        env.render = False
        env.reset(row["seed"], options={"profile": "public", "room": row["room"]})
        if env.state_hash() != row["initial_state"]:
            raise ValueError("Initial physics state differs")
        calls = 0
        result = None
        with gzip.open(journal, "rt") as stream:
            for line in stream:
                event = json.loads(line)
                if event["step"] != env.step_count or result and result.done:
                    raise ValueError("Journal step mismatch")
                if event["event"] == "observation":
                    if calls == 0:
                        validate_views(event["goal"])
                    validate_views(event["images"])
                    np.testing.assert_allclose(event["proprio"]["joint_pos"], env.data.qpos[:6], atol=1e-8)
                    calls += 1
                elif event["event"] == "step":
                    before = env.target.copy()
                    req = event["requested"]
                    result = env.step(eng.schema.JointDelta(req[:6], req[6]))
                    np.testing.assert_allclose([*(env.target - before), req[6]], event["applied"], atol=1e-10)
                else:
                    raise ValueError("Unexpected journal event")
        if calls != row["calls"] or env.step_count != row["steps"] or not result or not result.done:
            raise ValueError("Incomplete replay")
        if result.success != row["success"] or result.score != row["score"]:
            raise ValueError("Terminal score mismatch")
        for name, expected in row["final_poses"].items():
            actual = pose(env, name)
            for key in actual:
                np.testing.assert_allclose(actual[key], expected[key], rtol=0, atol=1e-10)
        return dict(asset=asset["id"], seed=row["seed"], steps=env.step_count,
                    score=result.score, success=result.success, verified_observations=calls)
    finally:
        env.close()


def verify(args):
    os.environ["RC_SAFETY_STOP"] = "enforce"
    eng = engine.load(args.engine)
    from rc_engine.tasks import tabletop as tt
    manifest = args.panel / "manifest.json"
    report = json.loads(manifest.read_text())
    catalog = args.assets / "assets.json"
    if report["assets_sha256"] != sha(catalog) or report["split"] != SPLIT or report["training_eligible"]:
        raise ValueError("Wrong catalog or partition")
    assets = {r["id"]: r for r in json.loads(catalog.read_text())["assets"]}
    panel = [(r["asset"], r["seed"]) for r in report["rows"]]
    expected = [(a["id"], seed) for a in assets.values() for seed in SEEDS[a["kind"]]]
    if sorted(panel) != sorted(expected):
        raise ValueError("Missing or duplicate case")
    rows = [replay(eng, tt, row, assets[row["asset"]], args.assets, args.panel) for row in report["rows"]]
    return dict(panel_manifest_sha256=sha(manifest), rows=rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("assets", "panel", "engine"):
        parser.add_argument("--" + arg, type=Path, required=True)
    print(json.dumps(verify(parser.parse_args()), indent=2, allow_nan=False))
