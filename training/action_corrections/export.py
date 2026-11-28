"""Build a pure-Python inference source tree and an independently publishable checkpoint."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import shutil
import subprocess

from .panel import SOURCE,PACK,CALIBRATION

RUNTIME_FILES=("kinematics.py","vision.py","tray.py","registration.py","clipped_tray.py",
               "washer_rim.py","fixture/perception.py","bolt_transport/pose.py")
OWN=("features.py","model.py","runtime_vision.py","participant.py")


def build(frozen,checkpoint,output):
    source=output/"source"
    weights=output/"weights"
    source.mkdir(parents=True,exist_ok=False)
    weights.mkdir()
    for name in RUNTIME_FILES:
        path=source/name
        path.parent.mkdir(parents=True,exist_ok=True)
        shutil.copy2(frozen/name,path)
    for name in ("fixture","bolt_transport","learned_motion"):
        (source/name).mkdir(exist_ok=True)
        (source/name/"__init__.py").write_text("")
    own=Path(__file__).parent
    for name in OWN:shutil.copy2(own/name,source/"learned_motion"/name)
    manifest=dict(schema_version=3,contract="v0",entry_point="learned_motion.participant:LearnedMotorPolicy")
    (source/"manifest.json").write_text(json.dumps(manifest,indent=2)+"\n")
    shutil.copytree(frozen/"scripts",source/"scripts",ignore=shutil.ignore_patterns("__pycache__"))
    files={}
    for file in checkpoint.glob("*.npz"):
        shutil.copy2(file,weights/file.name)
        files[file.name]=sha256(file.read_bytes()).hexdigest()
    config=dict(format="reality-check-conditional-joint-primitive-v1",files=files,
        source_revision=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip(),
        demonstration_controller=SOURCE,organiser_pack=PACK,calibration=CALIBRATION,
        inputs="current and goal RGB, instruction context, proprioception",
        outputs="six commanded-joint target increments in radians plus absolute gripper [0,1]",
        nominal_prefix=4,trained_knots=64,trained_parameters="conditional joint trajectories and gripper schedules")
    (weights/"model_config.json").write_text(json.dumps(config,indent=2)+"\n")
    provenance=json.loads((checkpoint/"fit.json").read_text())
    for record in provenance["records"]:
        record["source"]="/".join(Path(record["source"]).parts[-3:])
    (weights/"training_provenance.json").write_text(json.dumps(provenance,indent=2)+"\n")
    runtime=weights/"runtime"
    shutil.copytree(source,runtime,ignore=shutil.ignore_patterns("scripts","manifest.json","__pycache__"))
    script='''"""One observation CLI for the standalone learned motor checkpoint."""
import argparse
import json
from pathlib import Path
import sys
root=Path(__file__).resolve().parent
sys.path.insert(0,str(root/"runtime"))
from learned_motion.model import LearnedPolicy
p=argparse.ArgumentParser()
p.add_argument("observation",type=Path)
a=p.parse_args()
print(json.dumps(LearnedPolicy(root).act(json.loads(a.observation.read_text()))))
'''
    (weights/"run_inference.py").write_text(script)
    for file in ("ATTRIBUTION.md","MODEL_CARD.md","LICENSE"):
        if (own/file).exists():shutil.copy2(own/file,weights/("README.md" if file=="MODEL_CARD.md" else file))
    inventory={str(p.relative_to(output)):sha256(p.read_bytes()).hexdigest() for p in output.rglob("*") if p.is_file()}
    (output/"export.json").write_text(json.dumps(inventory,indent=2)+"\n")
    print(output.resolve())


if __name__=="__main__":
    p=argparse.ArgumentParser()
    for name in ("frozen","checkpoint","output"):p.add_argument(name,type=Path)
    args=p.parse_args()
    build(args.frozen,args.checkpoint,args.output)
