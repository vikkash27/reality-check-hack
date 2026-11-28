"""Report local prerequisites without installing packages or starting paid resources."""
from __future__ import annotations

import argparse
import json
import platform
from pathlib import Path
import shutil

ROOT = Path(__file__).resolve().parents[1]


def main() -> int:
    argparse.ArgumentParser(description=__doc__).parse_args()
    print(f"Python: {platform.python_version()} ({platform.machine()})")
    for name in ("git", "uv", "docker", "gh"):
        print(f"{name}: {shutil.which(name) or 'not found'}")
    config = json.loads((ROOT / "configs/participant_pack.json").read_text())
    pack = ROOT / config["import_destination"]
    print(f"Participant pack: {'imported' if (pack / 'PUBLISHED_FROM').is_file() else 'not imported'}")
    print(f"Practice environment: {'present' if (pack / 'runner/.venv/bin/python').is_file() else 'not prepared'}")
    print("\nFirst local check: make check")
    print("Import supplied pack: make pack PACK_ZIP=/absolute/path/reality-check-contestant-pack.zip")
    print("Then follow docs/competition/contestants/PRACTICE.md to prepare the runner and engine.")
    print("Docker command availability does not prove a running daemon or GPU access.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
