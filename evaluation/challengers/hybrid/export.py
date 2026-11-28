"""Export the camera controller and hybrid participant entrypoint to a fresh directory."""
import argparse
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

from evaluation.challengers.washer_tray.export import export as export_washer
from evaluation.kazy_release import CODE, MODEL

ROOT = Path(__file__).resolve().parents[3]
DEFAULT_RELEASE = ROOT / ".local/releases/kazy" / f"{CODE}-{MODEL}"


def export(destination, release=DEFAULT_RELEASE):
    if destination.exists():
        raise FileExistsError(f"Choose a fresh export directory: {destination}")
    destination.parent.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(dir=destination.parent) as temporary:
        stage = export_washer(Path(temporary) / "candidate", release)
        package = stage / "hybrid"
        package.mkdir()
        for name in ("__init__.py", "planner.py", "policy.py"):
            shutil.copyfile(Path(__file__).with_name(name), package / name)
        manifest = {"contract": "v0", "schema_version": 3, "entry_point": "hybrid.policy:HybridPolicy"}
        (stage / "manifest.json").write_text(json.dumps(manifest) + "\n")
        stage.rename(destination)
    return destination


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--release", type=Path, default=DEFAULT_RELEASE)
    args = parser.parse_args()
    print(export(args.destination, args.release))
