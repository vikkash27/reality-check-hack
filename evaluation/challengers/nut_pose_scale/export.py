"""Rebuild the source-only nut-pose challenger from the exact shipping Git tree."""
import argparse
from pathlib import Path
import subprocess
import tarfile
from tempfile import TemporaryDirectory

BASE = "7dc723c6ce81fac35d72a179f6be42bc5663d0c3"


def export(destination):
    destination = Path(destination).resolve()
    if destination.exists():
        raise FileExistsError(destination)
    here = Path(__file__).resolve().parent
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent) as tmp:
        tmp = Path(tmp)
        source = tmp / "source"
        source.mkdir()
        archive = tmp / "base.tar"
        subprocess.run(["git", "archive", "--format=tar", "-o", str(archive), BASE], cwd=here.parents[2], check=True)
        with tarfile.open(archive) as tree:
            tree.extractall(source, filter="data")
        # A private index keeps application independent of the invoking checkout.
        subprocess.run(["git", "init", "-q", str(source)], check=True)
        subprocess.run(["git", "apply", "--whitespace=error", str(here / "source.patch")],
                       cwd=source, check=True)
        (source / ".git").rename(tmp / "index")
        source.rename(destination)
    return destination


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("destination", type=Path)
    export(cli.parse_args().destination)
