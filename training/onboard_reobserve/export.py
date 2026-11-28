"""Materialize pinned CPU participants and exact offline weights outside the checkout."""
import argparse
from hashlib import sha256
import io
import json
from pathlib import Path
import shutil
import subprocess
import tarfile

HERE = Path(__file__).resolve().parent
BASE = "7dc723c6ce81fac35d72a179f6be42bc5663d0c3"
PILOT = "31fee61e"
OPENING = "6fc8429"
VERIFIED = "c0e6445"
CAL_SHA = "a52fd0e9b106abe1fd365b623806644de684725c87555915fe491c435ce78060"
OPENING_SHA = "809561e7b7a0c36b641fe11f439d673fced7c96ec2ae2af95f3ed10d8135de73"
ARMS = ("baseline", "verified", "geometric", "student", "opening")


def archive(commit, dest, paths=()):
    data = subprocess.check_output(["git", "-C", HERE.parents[1], "archive", commit, *paths])
    with tarfile.open(fileobj=io.BytesIO(data)) as tar:
        tar.extractall(dest, filter="data")


def run(root, calibration, opening=None, model=None):
    if sha256((calibration / "calibration.npz").read_bytes()).hexdigest() != CAL_SHA:
        raise ValueError("Wrong participant calibration")
    if opening is not None and sha256(opening.read_bytes()).hexdigest() != OPENING_SHA:
        raise ValueError("Wrong opening-only competitor")
    weights = root / "weights"
    shutil.copytree(calibration, weights)
    from .train import MODEL_SHA, write_frozen_fit
    candidate = weights / "reobserve.json"
    if model is None:
        write_frozen_fit(candidate)
    else:
        if sha256(model.read_bytes()).hexdigest() != MODEL_SHA:
            raise ValueError("Incorrect recovery head")
        shutil.copyfile(model, candidate)
    if opening is not None:
        shutil.copyfile(opening, weights / "opening.json")
    for arm in (ARMS if opening is not None else ("student",)):
        src = root / arm
        src.mkdir()
        archive(VERIFIED if arm == "verified" else BASE, src)
        if arm in ("student", "geometric"):
            package = src / "onboard"
            package.mkdir()
            for file in ("policy.py", "head.py"):
                shutil.copyfile(HERE / file, package / file)
            archive(PILOT, src, tuple(f"evaluation/gemini_phase_planner/{file}.py"
                                      for file in ("primitives", "interface", "perception", "__init__")))
            # Explicit regular package ensures evaluation resolves inside the export.
            (src / "evaluation/__init__.py").touch()
            entry = "onboard.policy:" + ("Student" if arm == "student" else "Geometric")
        elif arm == "opening":
            files = ("common.py", "protocol.json", "model.py", "student.py")
            archive(OPENING, src, tuple(f"training/grasp_outcome/{f}" for f in files))
            shutil.move(src / "training/grasp_outcome", src / "opening")
            (src / "opening/entry.py").write_text(
                "import json, os\nfrom pathlib import Path\nfrom .student import build\n"
                "from .model import NAMES\nfrom rc_sdk.policy import Policy\n"
                "class Opening(Policy):\n"
                "    def load(self):\n"
                "        weights = Path(os.environ.get('RC_WEIGHTS_DIR', '/weights'))\n"
                "        head = json.loads((weights/'opening.json').read_text())['opening_only']\n"
                "        for key, value in [('mean',0.),('scale',1.),('coef',0.)]:\n"
                "            head[key].extend([value]*(len(NAMES)-1))\n"
                "        self.impl = build({'paired':head})\n"
                "    def act(self, obs): return self.impl.act(obs)\n"
                "    def diagnostics(self): return self.impl.diagnostics()\n"
            )
            entry = "opening.entry:Opening"
        else:
            continue
        manifest = src / "manifest.json"
        cfg = json.loads(manifest.read_text())
        cfg["entry_point"] = entry
        manifest.write_text(json.dumps(cfg) + "\n")


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    for name in ("root", "calibration"):
        cli.add_argument(name, type=Path)
    cli.add_argument("opening", type=Path, nargs="?", help="Supply pinned control to build all five arms")
    cli.add_argument("--model", type=Path, help="Use an external byte-identical immutable export")
    args = cli.parse_args()
    run(args.root, args.calibration, args.opening, args.model)
