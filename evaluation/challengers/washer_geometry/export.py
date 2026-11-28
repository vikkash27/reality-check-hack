"""Stage a separately named frozen-fixture candidate with two detector call sites overridden."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil

from .install import install_washer_detector

SOURCE_ARCHIVE = Path(__file__).resolve().parents[1]/"fixture/evidence/full-v3-fresh.json"


def export(source,destination):
    if destination.exists():
        raise FileExistsError(destination)
    expected=json.loads(SOURCE_ARCHIVE.read_text())["sources"]
    for rel,h in expected.items():
        if hashlib.sha256((source/rel).read_bytes()).hexdigest()!=h:
            raise ValueError(f"Input v3 source differs: {rel}")
    destination.mkdir(parents=True)
    for rel in expected:
        p=destination/rel
        p.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(source/rel,p)
    # The archived Python-only manifest omits the organiser's six self-test JPEGs.
    repo=Path(__file__).resolve().parents[3]
    shutil.copytree(repo/"scripts/sample_obs",destination/"scripts/sample_obs")
    shutil.copyfile(repo/"evaluation/challengers/vision_ik/ATTRIBUTION.md",destination/"ATTRIBUTION.md")
    install_washer_detector(destination)
    (destination/"manifest.json").write_text(json.dumps(dict(schema_version=3,contract="v0",entry_point="fixture.policy:FixturePolicy"))+"\n")
    return destination


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("source",type=Path)
    p.add_argument("destination",type=Path)
    a=p.parse_args()
    export(a.source,a.destination)
