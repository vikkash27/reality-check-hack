"""Stage the isolated M30 transport next to the original guarded fixture and washer skills."""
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
    destination.parent.mkdir(parents=True,exist_ok=True)
    with TemporaryDirectory(dir=destination.parent) as temp:
        staged=export_fixture(Path(temp)/"source",release,guarded=True)
        package=staged/"bolt_transport"
        package.mkdir()
        for name in ("__init__","pose","controller","entrypoint"):
            shutil.copy2(Path(__file__).with_name(name+".py"),package/(name+".py"))
        manifest=json.loads((staged/"manifest.json").read_text())
        manifest["entry_point"]="bolt_transport.entrypoint:TransportPolicy"
        (staged/"manifest.json").write_text(json.dumps(manifest)+"\n")
        staged.rename(destination)
    return destination


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("destination",type=Path)
    print(export(cli.parse_args().destination))
