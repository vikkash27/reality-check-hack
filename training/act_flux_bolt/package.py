"""Build the public participant code archive without training data or weights."""

import hashlib
import zipfile
from pathlib import Path


def pack(source, dest):
    root = Path(source)
    keep = []
    for path in root.rglob("*"):
        if not path.is_file():
            continue
        name = path.relative_to(root)
        if "__pycache__" in name.parts or name.parts[0] in {
            "calibration",
            "scripts",
            "examples",
        }:
            continue
        if name.parts[:2] == ("training", "act_flux_bolt") and name.name not in {
            "__init__.py",
            "model.py",
            "spec.py",
            "encoder.py",
            "participant.py",
        }:
            continue
        if name.parts[:2] == ("training", "act_bolt") and name.name not in {
            "__init__.py",
            "model.py",
            "spec.py",
        }:
            continue
        keep.append(name)
    inventory = {}
    with zipfile.ZipFile(dest, "x", compression=zipfile.ZIP_DEFLATED) as archive:
        for name in sorted(keep):
            data = (root / name).read_bytes()
            info = zipfile.ZipInfo(str(name), date_time=(2026, 11, 28, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            archive.writestr(info, data)
            inventory[str(name)] = hashlib.sha256(data).hexdigest()
    return inventory
