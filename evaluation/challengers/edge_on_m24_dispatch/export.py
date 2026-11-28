"""Assemble a participant in a new directory using immutable Git objects."""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory

HERE = Path(__file__).resolve().parent
PREVIOUS = "245a09ec7a067cf252afe32477116be463fee657"
TREES = {
    "shipping": "89af0a077bef7774df19ccc9b65c1721236b2fda49b2a0c2b17ca6ed2edd18f6",
    "previous": "beca5c7096ada5bedab5177ccb25b7c96f311fc439f006ef46397b17c5067e30",
    "candidate": "14c6db7170fa28da612d4a71429bded1ac5d5352a47f6714599a52ff27114765",
}
PRIOR_DIR = "evaluation/challengers/edge_on_nut"


def export(root, arm):
    root = root.resolve()
    with TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        # Reuse the exact study's exporter so the control and primitive are byte-pinned.
        for name in ("export.py", "source.patch", "edge_grasp.py"):
            (tmp / name).write_bytes(subprocess.check_output(
                ["git", "show", f"{PREVIOUS}:{PRIOR_DIR}/{name}"]))
        def prior(destination, selection):
            subprocess.run([sys.executable, str(tmp / "export.py"), str(destination), selection],
                           env=dict(os.environ, GIT_CEILING_DIRECTORIES=str(tmp)), check=True)
        if arm == "previous":
            # The historical git-apply command must run outside the scaffold.
            prior(tmp / "standalone", "candidate")
            shutil.copytree(tmp / "standalone", root)
            return
        prior(root, "shipping")
        if arm == "shipping":
            return
        source = tmp / "previous"
        prior(source, "candidate")
        # Isolate the five primitive modules. Their absolute intra-primitive imports
        # become relative; the original shipping modules and their globals stay intact.
        package = root / "edge24"
        package.mkdir()
        (package / "__init__.py").touch()
        for filename in ("fixture/nut.py", "fixture/perception.py", "kit_choice.py",
                         "edge_grasp.py", "fastener_goals/policy.py", "rgb_readout.py"):
            code = (source / filename).read_text()
            if filename.endswith("/policy.py"):
                code = code.split("class GroundedBolt(")[0]
            if filename == "rgb_readout.py":
                code = code.split("def install(")[0]
            code = (code.replace("from fixture import perception", "from . import perception")
                    .replace("from fixture.nut import", "from .nut import")
                    .replace("from kit_choice import", "from .kit_choice import")
                    .replace("import kit_choice as kit", "from . import kit_choice as kit")
                    .replace("from edge_grasp import", "from .edge_grasp import")
                    .replace("from .grounding import ground", "from fastener_goals.grounding import ground"))
            (package / Path(filename).name).write_text(code)
        shutil.copyfile(HERE / "dispatch.py", root / "dispatch.py")
        manifest = root / "manifest.json"
        value = json.loads(manifest.read_text())
        value["entry_point"] = "dispatch:EdgeDispatch"
        manifest.write_text(json.dumps(value, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("arm", choices=("shipping", "previous", "candidate"))
    export(**vars(p.parse_args()))
