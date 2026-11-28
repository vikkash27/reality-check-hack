"""Build an immutable participant source bundle from the verified component exporters."""
import argparse
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

from evaluation.challengers.fastener_goals.export import export as export_goals
from evaluation.challengers.hybrid.export import DEFAULT_RELEASE
from evaluation.challengers.washer_geometry.install import install_washer_detector


def export(destination, release=DEFAULT_RELEASE, *, washer_release=False):
    destination = Path(destination)
    if destination.exists():
        raise FileExistsError(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    here = Path(__file__).resolve().parent
    with TemporaryDirectory(dir=destination.parent) as temp:
        source = export_goals(Path(temp) / "candidate", release)
        install_washer_detector(source)
        if washer_release:
            from evaluation.challengers.washer_release.install import install_washer_release
            install_washer_release(source)
        (source / "bolt_transport").mkdir()
        for name in ("__init__.py", "controller.py", "pose.py", "entrypoint.py"):
            shutil.copyfile(here.parent / "bolt_transport" / name, source / "bolt_transport" / name)
        package = source / "combined"
        package.mkdir()
        for name in ("policy.py", "__init__.py"):
            shutil.copyfile(here / name, package / name)
        manifest = {"schema_version": 3, "contract": "v0", "entry_point": "combined.policy:CombinedPolicy"}
        (source / "manifest.json").write_text(json.dumps(manifest) + "\n")
        source.rename(destination)
    return destination


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--washer-release", action="store_true", help="Enable the visually verified washer drop")
    args = parser.parse_args()
    print(export(args.destination, washer_release=args.washer_release))
