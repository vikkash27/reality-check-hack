"""Reconstruct the prior participant and the exact terminal evaluator from Git."""

import argparse
import io
import json
import os
import shutil
import subprocess
import tarfile
from hashlib import sha256
from pathlib import Path

BASE = "7dc723c6ce81fac35d72a179f6be42bc5663d0c3"
HARNESS = "785ce036d606b0a1c6498dcc0f044261c2a3a24e"
PATH = "evaluation/challengers/goal_contrast_v2"
HERE = Path(__file__).resolve().parent


def git(*args):
    return subprocess.check_output(["git", *args], cwd=HERE.parents[1])


def setup(run):
    harness = run / "harness"
    harness.mkdir(parents=True)
    for name in [
        "worker.py",
        "identity.py",
        "panel.py",
        "freeze.json",
        "tray_choice.py",
        "test_panel.py",
    ]:
        (harness / name).write_bytes(git("show", f"{HARNESS}:{PATH}/{name}"))
    prior = run / "arms/prior"
    with tarfile.open(fileobj=io.BytesIO(git("archive", BASE))) as tar:
        tar.extractall(prior, filter="data")
    shutil.copy2(harness / "tray_choice.py", prior)
    # Apply the same small dispatch hook as the pinned export; compare whole tree.
    path = prior / "fastener_goals/policy.py"
    old = "        if selector:\n            grounded = nut_placement(obs, selector)"
    new = """        from tray_choice import tray_selector, placement
        to_tray = tray_selector(self.instruction)
        if to_tray:
            grounded = placement(obs, to_tray)
            if not grounded[0]:
                self.fixture = True  # Reject contradictory goal evidence without fallback.
                self.pending.clear()
        elif selector:
            grounded = nut_placement(obs, selector)"""
    path.write_text(path.read_text().replace(old, new))
    freeze = json.loads((harness / "freeze.json").read_text())
    import sys

    sys.path.insert(0, str(harness))
    import importlib

    importlib.invalidate_caches()
    from identity import tree

    if tree(prior) != freeze["arms"]["challenger"]:
        raise ValueError("prior participant digest mismatch")


def export(run, arm, model=None):
    dst = run / "arms" / arm
    shutil.copytree(
        run / "arms/prior", dst, ignore=shutil.ignore_patterns("__pycache__")
    )
    shutil.copy2(HERE / "selector.py", dst / "incremental_selector.py")
    if model:
        weights = run / "weights" / arm
        shutil.copytree(os.environ["RC_WEIGHTS_DIR"], weights)
        shutil.copy2(model, weights / "selector.json")
        shutil.copy2(run / "stem.json", weights / "stem.json")
        module = dst / "incremental_selector.py"
        needle = 'MODEL_SHA = ""'
        assert module.read_text().count(needle) == 1
        pin = sha256(model.read_bytes()).hexdigest()
        module.write_text(module.read_text().replace(needle, f'MODEL_SHA = "{pin}"'))
        # Validate the exact head and frozen projection during participant startup.
        entry = dst / "transfer_dispatch/policy.py"
        source = entry.read_text()
        hook = "        self.original = CombinedPolicy()"
        assert source.count(hook) == 1
        entry.write_text(
            source.replace(
                hook,
                """        from incremental_selector import load_model, stem
        from pathlib import Path
        import os
        load_model()
        stem(Path(os.environ.get("RC_WEIGHTS_DIR", "/weights")) / "stem.json")
"""
                + hook,
            )
        )
    for file, old in [
        ("tray_choice.py", "source = choose(selector, inventory, tray[0])"),
        (
            "kit_choice.py",
            "source = choose(selector, inventory, tray_from_registration(wrist)[0])",
        ),
    ]:
        path = dst / file
        src = path.read_text()
        assert src.count(old) == 1
        # Preserve the original relative selectors and motor stages.
        src = src.replace(
            old,
            "from incremental_selector import select\n    source = (select(obs, selector, inventory)"
            + " if selector in ('m24', 'm30', 'm36') else "
            + old.split(" = ")[1]
            + ")",
        )
        path.write_text(src)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("run", type=Path)
    args = cli.parse_args()
    setup(args.run)
    export(args.run, "rgb")
