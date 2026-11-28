"""Package the fixture candidate alongside the frozen baseline tray controller."""
import argparse
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

from evaluation.challengers.hybrid.export import DEFAULT_RELEASE, export as export_hybrid


def export(destination, release=DEFAULT_RELEASE, guarded=False):
    destination = Path(destination)
    if destination.exists():
        raise FileExistsError(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent) as tmp:
        stage = export_hybrid(Path(tmp) / "candidate", release)
        package = stage / "fixture"
        package.mkdir(parents=True)
        modules = ["__init__", "policy", "nut", "bolt", "perception"]
        if guarded:
            modules.extend(["guarded", "bolt_identity", "clearance"])
        for module in modules:
            path = Path(__file__).with_name(module + ".py")
            shutil.copy(path, package / path.name)
        manifest = {"schema_version":3,"contract":"v0","entry_point":"fixture.policy:FixturePolicy"}
        if guarded:
            manifest["entry_point"] = "fixture.guarded:GuardedFixturePolicy"
        (stage / "manifest.json").write_text(json.dumps(manifest) + "\n")
        stage.rename(destination)
    return destination


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("destination", type=Path)
    cli.add_argument("--guarded", action="store_true")
    args = cli.parse_args()
    print(export(args.destination, guarded=args.guarded))
