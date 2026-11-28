"""Install the tested washer detector into one prepared, opt-in participant export."""
import argparse
import hashlib
import os
from pathlib import Path
from tempfile import TemporaryDirectory

FROZEN_WASHER = "c1ab1c7b4383152690a62ca1d1fe1ea7e54a4565f230d8def3ccb0c53fa572da"
PATCHED_WASHER = "67f6b8ead1302f59ee2f8e904fd97baf61220230cfc6ed9fd2dde4b85e2c7279"
RIM_SOURCE = "c4512483e8275f2a707b89c44f1b48840fbbf1a8848c4d7c34394d1101612a25"


def install_washer_detector(export_dir):
    """Patch only washer.py and provide washer_rim.py. The caller owns the chosen export."""
    target = Path(export_dir)
    washer = target / "washer.py"
    rim = target / "washer_rim.py"
    original = washer.read_bytes()
    checksum = hashlib.sha256(original).hexdigest()
    detector = Path(__file__).with_name("rim.py").read_bytes()
    if hashlib.sha256(detector).hexdigest() != RIM_SOURCE:
        raise ValueError("Detector does not match the evaluated source")
    if rim.exists() and rim.read_bytes() != detector:
        raise ValueError("An incompatible washer_rim.py already exists")
    if checksum == PATCHED_WASHER and rim.exists():
        return target
    if checksum not in (FROZEN_WASHER, PATCHED_WASHER):
        raise ValueError("washer.py differs from the supported controller")
    code = original.decode()
    if checksum == FROZEN_WASHER:
        substitutions = {
            "from vision import blobs, decode, fixture":
                "from vision import blobs, decode, fixture\nfrom washer_rim import side_prior, wrist_refine",
            "self.target = side_washer(right, goal)":
                "self.target, self.use_chromatic_rim = side_prior(right, goal, side_washer)",
            'ring_from_wrist(decode(obs["images"]["wrist"]), pose, self.target)':
                'wrist_refine(decode(obs["images"]["wrist"]), pose, self.target, self.use_chromatic_rim, ring_from_wrist)',
        }
        for before, after in substitutions.items():
            if code.count(before) != 1:
                raise ValueError("Expected exactly one frozen detector call site")
            code = code.replace(before, after)
    if hashlib.sha256(code.encode()).hexdigest() != PATCHED_WASHER:
        raise ValueError("Installed controller differs from the evaluated adapter")
    # Publish the dependency first. An interrupted install can be retried safely.
    with TemporaryDirectory(dir=target) as directory:
        staged = Path(directory)
        (staged / washer.name).write_bytes(code.encode())
        (staged / rim.name).write_bytes(detector)
        if not rim.exists():
            try:
                os.link(staged / rim.name, rim)
            except FileExistsError:
                if rim.read_bytes() != detector:
                    raise ValueError("Concurrent incompatible detector install")
        if checksum == FROZEN_WASHER:
            os.replace(staged / washer.name, washer)
    return target


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("export_dir", type=Path)
    install_washer_detector(parser.parse_args().export_dir)
