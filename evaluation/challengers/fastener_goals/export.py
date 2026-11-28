"""Stage the independent challenger on top of the verified frozen release."""
import argparse
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

from evaluation.challengers.fixture.export import export as export_fixture
from evaluation.challengers.hybrid.export import DEFAULT_RELEASE


def export(destination, release=DEFAULT_RELEASE):
    destination = Path(destination)
    if destination.exists():
        raise FileExistsError(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    here = Path(__file__).parent
    with TemporaryDirectory(dir=destination.parent) as directory:
        stage = export_fixture(Path(directory) / 'src', release, guarded=True)
        shutil.copyfile(here.parent / 'fixture/intent.py', stage / 'fixture/intent.py')
        package = stage / 'fastener_goals'
        package.mkdir()
        for name in ('__init__.py', 'policy.py', 'grounding.py'):
            shutil.copyfile(here / name, package / name)
        manifest = dict(contract='v0', schema_version=3, entry_point='fastener_goals.policy:FastenerPolicy')
        (stage / 'manifest.json').write_text(json.dumps(manifest) + '\n')
        stage.rename(destination)
    return destination


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('destination', type=Path)
    parser.add_argument('--release', type=Path, default=DEFAULT_RELEASE)
    args = parser.parse_args()
    export(args.destination, args.release)
