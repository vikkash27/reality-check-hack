"""Render a target-only brass control using the current pack's Project Sim material values."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image

from data_pipeline.sim.engine import load


def render(run, engine):
    manifest = json.loads((run / "pack/manifest.json").read_text())
    source = engine / "rc_engine/assets/fasteners/manifest.json"
    brass = json.loads(source.read_text())["materials"]["brass"]
    eng = load(engine)
    env = eng.TabletopEnv(manifest["task"])
    try:
        for c in manifest["cases"]:
            seed = c["seed"]
            env.reset(seed)
            m = env.model
            material = m.material("mat_" + c["target"])
            for group, state in (("current", env.data), ("goal", env._goal_data)):
                if (
                    hashlib.sha256(state.qpos.tobytes()).hexdigest()
                    != c["poses"][group]["qpos_sha256"]
                ):
                    raise ValueError("Reset drift")
            original = [
                getattr(material, k).copy() for k in ("rgba", "specular", "shininess")
            ]
            material.rgba[:] = brass["rgba"]
            material.specular[:] = brass["specular"]
            material.shininess[:] = brass["shininess"]
            for group, state in (("current", env.data), ("goal", env._goal_data)):
                for role in manifest["roles"]:
                    img = env._grab(state, role, tuple(manifest["size"]))
                    stem = f"{seed}_{group}_{role}"
                    Image.fromarray(img).save(run / f"{stem}_native_brass.png")
            material.rgba[:], material.specular[:], material.shininess[:] = original
            for role in manifest["roles"]:
                restored = env._grab(env.data, role, tuple(manifest["size"]))
                native = np.asarray(
                    Image.open(run / f"{seed}_current_{role}_native.png")
                )
                if not np.array_equal(native, restored):
                    raise ValueError("Native RGB changed after restoring material")
    finally:
        env.close()
    print("Restored native RGB for all 12 reset views. Material", brass)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("engine", type=Path)
    args = parser.parse_args()
    render(args.run, args.engine)
