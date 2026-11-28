"""Opt in to the washer release controller inside a prepared rim-detector export."""
import argparse
import hashlib
import os
from pathlib import Path
from tempfile import TemporaryDirectory

from evaluation.challengers.washer_geometry.install import PATCHED_WASHER

CALL='        goal = np.r_[xy, TABLE_Z + HEIGHTS[self.stage]]'
PATCH='''        update_release(self, obs, pose)
        xy, height = release_waypoint(self, xy, HEIGHTS[self.stage])
        goal = np.r_[xy, TABLE_Z + height]'''
GRIP="        grip = GRIPPER.get(self.stage, 0.)"
RELIEF="        grip = release_grip(self,pose,GRIPPER.get(self.stage, 0.))"
IMPORT='from washer_release_servo import update_release, release_waypoint, release_grip\n'


def install_washer_release(export_dir):
    folder=Path(export_dir)
    path=folder/"washer.py"
    code=path.read_text()
    support=folder/"washer_release_servo.py"
    detector=Path(__file__).with_name("release.py").read_bytes()
    if support.exists() and support.read_bytes()!=detector:
        raise ValueError("Conflicting washer release module")
    original=code.replace(IMPORT,"").replace(PATCH,CALL).replace(RELIEF,GRIP)
    if hashlib.sha256(original.encode()).hexdigest()!=PATCHED_WASHER or original.count(CALL)!=1:
        raise ValueError("Expected the evaluated rim-detector washer.py")
    patched=original.replace(CALL,PATCH).replace(GRIP,RELIEF).replace("from vision import",IMPORT+"from vision import",1)
    if code not in (original,patched):
        raise ValueError("Unrecognised partial release adaptation")
    with TemporaryDirectory(dir=folder) as temporary:
        stage=Path(temporary)
        (stage/support.name).write_bytes(detector)
        (stage/path.name).write_text(patched)
        if not support.exists():
            os.link(stage/support.name,support)
        if code!=patched:
            os.replace(stage/path.name,path)
    return folder


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("export_dir",type=Path)
    install_washer_release(p.parse_args().export_dir)
