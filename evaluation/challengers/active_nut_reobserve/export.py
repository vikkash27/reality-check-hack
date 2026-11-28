"""Stage the frozen participant and isolated experimental ablations."""
import argparse
import io
from pathlib import Path
import shutil
import tarfile

from evaluation.challengers.day2_camera_binding.export import git


BASE = "c11228afb56e525935cc41873a57bb8172a947c1"
POSE_DONOR = "5ee65e40d5bf6f3ab16800a587aed3b52e8e7fed"
HERE = Path(__file__).resolve().parent
ARMS = {"source-only": (True, False), "pose-only": (False, True), "combined": (True, True)}


def replace(content, old, new):
    if content.count(old) != 1:
        raise ValueError(f"Expected one export seam for {old!r}")
    return content.replace(old, new)


def build(root, base_repo, donor_repo):
    root.mkdir(parents=True)
    base = root / "frozen"
    with tarfile.open(fileobj=io.BytesIO(git(base_repo, "archive", BASE))) as archive:
        archive.extractall(base, filter="data")
    for name, (source, pose) in ARMS.items():
        arm = root / name
        shutil.copytree(base, arm)
        for module in ("hover", "nut_evidence", "look_controller"):
            shutil.copyfile(HERE / f"{module}.py", arm / f"{module}.py")
        (arm / "look_mode.py").write_text(f"SOURCE_LOOK = {source}\nPOSE_LOOK = {pose}\n")
        donor = lambda file: git(donor_repo, "show", f"{POSE_DONOR}:{file}").decode()
        (arm / "fixture/nut.py").write_text(donor("fixture/nut.py"))
        perception = donor("fixture/perception.py")
        perception = replace(perception, '    if nut_size != 30:\n        evidence =',
                             '    if kind == "nut":\n        evidence =')
        (arm / "fixture/perception.py").write_text(perception)
        kit = arm / "kit_choice.py"
        donor_kit = donor("kit_choice.py")
        first = donor_kit.index("@lru_cache(maxsize=len(NUT_MM))")
        last = donor_kit.index("@lru_cache(maxsize=1)\ndef kit_models")
        kit.write_text(replace(kit.read_text(), "@lru_cache(maxsize=1)",
                               donor_kit[first:last] + "@lru_cache(maxsize=1)")
                       + "\n" + donor_kit[donor_kit.index("\ndef wrist_pose"):])
        combined = arm / "combined/policy.py"
        combined.write_text(replace(combined.read_text(), "from fastener_goals.policy import FastenerPolicy",
                                    "from look_controller import ObservedFastenerPolicy as FastenerPolicy"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--base-repo", type=Path, default=Path.cwd())
    parser.add_argument("--donor-repo", type=Path, default=Path.cwd())
    build(**vars(parser.parse_args()))
