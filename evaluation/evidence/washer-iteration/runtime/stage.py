"""Build a local qualification-only root and confirm the immutable actor files."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import shutil

def stage(freeze, pack, output):
    src, weights = output/"source", output/"weights"
    src.mkdir(parents=True,exist_ok=False)
    weights.mkdir()
    pins=json.loads((freeze/"freeze.json").read_text())["files"]
    for rel, expected in pins.items():
        raw=(freeze/rel).read_bytes()
        if sha256(raw).hexdigest()!=expected:raise ValueError("Candidate freeze changed")
        (output/rel).write_bytes(raw)
    (src/"manifest.json").write_text(json.dumps({"schema_version":3,"contract":"v0","entry_point":"actor:LearnedActor"},indent=2)+"\n")
    for name in ("scripts","examples"):
        shutil.copytree(pack/"starter"/name,src/name,ignore=shutil.ignore_patterns("__pycache__","*.pyc"))
    actual={str(p.relative_to(output)):sha256(p.read_bytes()).hexdigest() for p in sorted(output.rglob("*")) if p.is_file()}
    (output/"provenance.json").write_text(json.dumps(dict(pack=(pack/"PUBLISHED_FROM").read_text().strip(),files=actual),indent=2)+"\n")


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    for arg in ("freeze","pack","output"):cli.add_argument(arg,type=Path)
    a=cli.parse_args();stage(a.freeze,a.pack,a.output)
