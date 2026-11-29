"""Freeze the latest classical export, optionally composing the measured tray fix."""
import argparse
import hashlib
import io
import json
from pathlib import Path
import subprocess
import tarfile
import tempfile

from evaluation.challengers.washer_tray.release_height import install_release_height

CODE = "c11228afb56e525935cc41873a57bb8172a947c1"
PRIOR = "7dc723c6ce81fac35d72a179f6be42bc5663d0c3"
MODEL = "3aa6a607cc642162ffb4c6c0946070bb4abf1fed"
ROOT = Path(__file__).resolve().parents[2]
WEIGHTS = {
    "calibration.npz": "a52fd0e9b106abe1fd365b623806644de684725c87555915fe491c435ce78060",
    "config.json": "1b26003df8de81bf0759dc4ce33142e23464eaf5350ada084bf5274695da6ef5",
}


def hashes(root):
    return {p.relative_to(root).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(Path(root).rglob("*")) if p.is_file()
            and not {".git", "__pycache__"}.intersection(p.relative_to(root).parts)}


def verify_weights(root):
    actual = hashes(root)
    for name, expected in WEIGHTS.items():
        if actual.get(name) != expected:
            raise ValueError(f"Wrong pinned calibration asset: {name}")
    return actual


def export(destination, repo=ROOT, baseline=False, revision=CODE):
    destination, repo = Path(destination), Path(repo)
    receipt = destination.with_name(destination.name + ".manifest.json")
    if destination.exists() or receipt.exists():
        raise FileExistsError(destination)
    if revision not in (CODE, PRIOR):
        raise ValueError("Only audited frozen classical revisions are supported")
    archive = subprocess.check_output(["git", "-C", str(repo), "archive", revision])
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent) as temporary:
        stage = Path(temporary) / "participant"
        stage.mkdir()
        with tarfile.open(fileobj=io.BytesIO(archive)) as stream:
            stream.extractall(stage, filter="data")
        before = hashes(stage)
        if not baseline:
            install_release_height(stage)
        after = hashes(stage)
        changed = [name for name in after if before.get(name) != after[name]]
        if changed != ([] if baseline else ["washer.py"]):
            raise ValueError(f"Unexpected participant changes: {changed}")
        manifest = {
            "task_id": "EVAL-MOD-01", "input_team_revision": "f9b931eecc4407231d894b8780c8025e2bca1522",
            "baseline_code_revision": revision, "measured_patch_baseline_revision": PRIOR,
            "model_repository": "vikkash27/reality-check-adaptive-policy", "model_revision": MODEL,
            "required_weights_sha256": WEIGHTS,
            "entry_point": json.loads((stage / "manifest.json").read_text())["entry_point"],
            "patch": None if baseline else "washer release/open palm heights 0.181 -> 0.220 m above table",
            "changed_participant_files": changed, "participant_sha256": after,
            "evidence_scope": "Prior 7dc native paired 10/13 -> 12/13; latest revision runtime still requires paired verification",
            "capabilities": json.loads(Path(__file__).with_name("capabilities.json").read_text()),
        }
        stage.rename(destination)
    receipt.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    return destination, receipt


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("destination", type=Path)
    cli.add_argument("--repo", type=Path, default=ROOT)
    cli.add_argument("--baseline", action="store_true", help="Keep exact original participant bytes")
    cli.add_argument("--revision", choices=(CODE, PRIOR), default=CODE)
    args = cli.parse_args()
    for path in export(args.destination, args.repo, args.baseline, args.revision):
        print(path)


if __name__ == "__main__":
    main()
