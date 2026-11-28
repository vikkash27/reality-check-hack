"""Read actual usage for one completed sandbox without re-entering its app."""

import argparse
import asyncio
import json
from pathlib import Path

from .native_launch import meter


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("sandbox")
    cli.add_argument("out", type=Path)
    a = cli.parse_args()
    a.out.write_text(json.dumps(asyncio.run(meter(a.sandbox)), indent=2))
