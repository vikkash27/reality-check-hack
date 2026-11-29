"""Install the measured washer release height in an isolated participant export."""
import argparse
import hashlib
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

# Original controller and the evaluated chromatic-rim composition from 7dc723c.
SUPPORTED = {
    "c1ab1c7b4383152690a62ca1d1fe1ea7e54a4565f230d8def3ccb0c53fa572da",
    "67f6b8ead1302f59ee2f8e904fd97baf61220230cfc6ed9fd2dde4b85e2c7279",
}
BEFORE = '"release": .181, "open": .181'
AFTER = '"release": .220, "open": .220'


def install_release_height(export_dir):
    """Raise release/open by 39 mm, retaining every other controller byte."""
    target = Path(export_dir) / "washer.py"
    original = target.read_text()
    restored = original.replace(AFTER, BEFORE)
    if hashlib.sha256(restored.encode()).hexdigest() not in SUPPORTED:
        raise ValueError("washer.py differs from the supported controller")
    if original.count(AFTER) == 1:
        return target
    if original.count(BEFORE) != 1:
        raise ValueError("Expected exactly one supported release-height setting")
    updated = original.replace(BEFORE, AFTER)
    with NamedTemporaryFile(mode="w", dir=target.parent, delete=False) as temporary:
        temporary.write(updated)
        staged = Path(temporary.name)
    try:
        os.replace(staged, target)
    finally:
        staged.unlink(missing_ok=True)
    return target


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("export_dir", type=Path)
    print(install_release_height(parser.parse_args().export_dir))
