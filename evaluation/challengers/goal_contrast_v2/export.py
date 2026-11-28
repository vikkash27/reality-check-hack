"""Reconstruct both exact participant directories from the pinned grey-kit Git tree."""
import argparse
import shutil
import subprocess
import tarfile
from pathlib import Path

BASE = "7dc723c6ce81fac35d72a179f6be42bc5663d0c3"
HERE = Path(__file__).resolve().parent


def build(root):
    root.mkdir(parents=True)
    incumbent = root / "champion"
    archive = root / "grey-kit.tar"
    subprocess.run(["git", "archive", "-o", str(archive.resolve()), BASE], cwd=HERE.parents[2], check=True)
    with tarfile.open(archive) as contents:
        contents.extractall(incumbent, filter="data")
    archive.unlink()
    challenger = root / "challenger"
    shutil.copytree(incumbent, challenger)
    shutil.copyfile(HERE / "tray_choice.py", challenger / "tray_choice.py")
    target = challenger / "fastener_goals/policy.py"
    src = target.read_text()
    old = "        if selector:\n            grounded = nut_placement(obs, selector)"
    assert src.count(old) == 1
    target.write_text(src.replace(old, """        from tray_choice import tray_selector, placement
        to_tray = tray_selector(self.instruction)
        if to_tray:
            grounded = placement(obs, to_tray)
            if not grounded[0]:
                self.fixture = True  # Reject contradictory goal evidence without fallback.
                self.pending.clear()
        elif selector:
            grounded = nut_placement(obs, selector)"""))


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("root", type=Path)
    build(cli.parse_args().root)
