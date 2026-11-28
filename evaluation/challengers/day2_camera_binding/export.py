"""Build exact frozen and overlaid participant directories into a new run path."""
import argparse
import io
from pathlib import Path
import shutil
import subprocess
import tarfile

BASE = "7dc723c6ce81fac35d72a179f6be42bc5663d0c3"
REGISTERED_TRAY = "785ce036d606b0a1c6498dcc0f044261c2a3a24e"
HERE = Path(__file__).resolve().parent


def git(repo, *args):
    return subprocess.check_output(["git", "-C", str(repo), *args])


def build(root, repo):
    root.mkdir(parents=True)
    champion = root / "champion"
    with tarfile.open(fileobj=io.BytesIO(git(repo, "archive", BASE))) as archive:
        archive.extractall(champion, filter="data")
    challenger = root / "challenger"
    shutil.copytree(champion, challenger)
    shutil.copyfile(HERE / "spatial_tray.py", challenger / "spatial_tray.py")
    (challenger / "tray_choice.py").write_bytes(git(
        repo, "show", f"{REGISTERED_TRAY}:evaluation/challengers/goal_contrast_v2/tray_choice.py"
    ))
    target = challenger / "fastener_goals/policy.py"
    content = target.read_text()
    old = "        if selector:\n            grounded = nut_placement(obs, selector)"
    if content.count(old) != 1:
        raise ValueError("Overlay seam does not match the frozen grey-kit participant")
    target.write_text(content.replace(old, """        from spatial_tray import request as spatial_request, placement
        nearer = spatial_request(self.instruction)
        if nearer is not None:
            grounded = placement(obs, nearer)
            if not grounded[0]:
                self.fixture = True
                self.pending.clear()
        elif selector:
            grounded = nut_placement(obs, selector)"""))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--git-source", type=Path, default=Path.cwd())
    args = parser.parse_args()
    build(args.root, args.git_source)
