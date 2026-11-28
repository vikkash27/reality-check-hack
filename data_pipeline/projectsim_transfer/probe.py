"""Run a frozen camera policy on native paired tray scenes with unseen Project Sim parts."""
import argparse
import base64
from dataclasses import dataclass, replace
import hashlib
import io
import json
import os
from pathlib import Path
import sys

import numpy as np
from PIL import Image, ImageDraw

from data_pipeline.sim.engine import load, provenance
from data_pipeline.sim.teacher import quat_to_mat
from evaluation.challengers.fixture.benchmark import trial

SEEDS = {"bolt": [93000,93002], "washer": [93001,93003]}


def native_part(src, directory, tt):
    @dataclass(frozen=True)
    class MaterialPart(tt.Part):
        source_density: float = 0.
        def mass_properties(self, density):
            return super().mass_properties(self.source_density)

    sc = src["sidecar"]
    dim = sc["part"]
    kind = dim["kind"]
    rotation = np.array(src["body_rotation"])
    com = rotation @ (np.array(sc["center_of_mass_m"]) - src["source_center_m"])
    basis = rotation @ quat_to_mat(np.array(sc["principal_axes_wxyz"]))
    inertia = basis @ np.diag(sc["principal_inertia_kg_m2"]) @ basis.T
    density = sc["density_kg_m3"]
    u = inertia/density
    common = dict(part_id=src["key"], shape=kind, source_density=density, standard=dim["standard"],
                  mesh_path=directory/(src["key"]+".obj"), volume=sc["volume_m3"], com=tuple(com),
                  inertia_unit=(u[0,0],u[1,1],u[2,2],u[0,1],u[0,2],u[1,2]))
    if kind=="bolt":
        length, total, flats, diameter = (dim[k]/1000 for k in ("length_mm","height_mm","flats_mm","diameter_mm"))
        head=total-length
        colliders=(tt.Cylinder(flats/2,head/2,(length/2,0,0),"x"),
                   tt.Cylinder(diameter/2,length/2,(-head/2,0,0),"x"))
        return MaterialPart(**common,colliders=colliders,length=length,head_height=head,across_flats=flats,diameter=diameter)
    thick, hole, outer = (dim[k]/1000 for k in ("height_mm","bore_mm","outside_mm"))
    return MaterialPart(**common,colliders=(tt.Cylinder(outer/2,thick/2),),thickness=thick,hole=hole,outer_diameter=outer)


class CameraCapture:
    def __init__(self, policy, path, env, kind):
        self.policy, self.path, self.env, self.kind = policy,path,env,kind
        self.start=None

    def act(self, packet):
        if packet["step"] == 0:
            self.start = self.env.part_pose(self.kind)[0].copy()
            strip=Image.new("RGB",(960,362))
            for j,role in enumerate(("wrist","left","right")):
                for row,channel in enumerate(("images","goal")):
                    img=Image.open(io.BytesIO(base64.b64decode(packet[channel][role])))
                    strip.paste(img.resize((320,180)),(320*j,row*182))
            strip.save(self.path,quality=88)
        return self.policy.act(packet)

    def diagnostics(self):
        return self.policy.diagnostics()


def evaluate(args):
    eng=load(args.engine)
    from rc_engine.tasks import tabletop as tt
    source=json.loads((args.sources/"assets.json").read_text())
    roots=Path(__file__).resolve().parents[2]
    expected=json.loads((roots/"evaluation/challengers/fixture/evidence/full-v3-fresh.json").read_text())["sources"]
    for name,h in expected.items():
        if hashlib.sha256((args.policy/name).read_bytes()).hexdigest()!=h:
            raise ValueError(f"Frozen policy mismatch: {name}")
    sys.path.insert(0,str(args.policy.resolve()))
    os.environ["RC_WEIGHTS_DIR"]=str(args.weights.resolve())
    from fixture.policy import FixturePolicy
    base=tt.TASKS["bolt_to_tray"]
    kit_manifest=eng.dir/"rc_engine/assets/fasteners/manifest.json"
    look=json.loads(kit_manifest.read_text())["materials"]
    args.out.mkdir(parents=True,exist_ok=False)
    report=dict(runtime=provenance(eng), code_revision="ef8a75abcd5b34829e66d3d7312c31671fd6fbde",
                policy_sources=expected, calibration_sha256={str(p.relative_to(args.weights)):hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(args.weights.rglob("*")) if p.is_file()},
                asset_source_sha256=hashlib.sha256((args.sources/"assets.json").read_bytes()).hexdigest(),
                participant_manifest_sha256=hashlib.sha256(kit_manifest.read_bytes()).hexdigest(),runs=[])
    for src in source["parts"]:
        part=native_part(src,args.sources,tt)
        if hashlib.sha256(part.mesh_path.read_bytes()).hexdigest()!=src["obj_sha256"]:
            raise ValueError("Altered prepared mesh")
        kind=part.shape
        original=base.scenes[int(kind=="washer")]
        for variant in ("participant","projectsim"):
            task=replace(original,task_id="projectsim_transfer_tray",variants=(),clutter=base.clutter)
            if variant=="projectsim":
                task=replace(task, parts=(replace(task.parts[0],part=part),))
            env=eng.TabletopEnv(task)
            try:
                material=src["sidecar"]["material"]
                mid=env.model.material("mat_"+kind).id
                geoms=[i for i in range(env.model.ngeom) if env.model.geom(i).name.startswith("part_"+kind+"_hit_")]
                if variant=="projectsim":
                    spec=look[material]
                    env._visual_defaults[5][mid]=spec["rgba"]
                    env._visual_defaults[6][mid]=spec["specular"]
                    env._visual_defaults[7][mid]=spec["shininess"]
                    env.model.geom_friction[geoms,0]=src["sidecar"]["sliding_friction"]
                for seed in SEEDS[kind]:
                    label=f"{kind}-{seed}-{variant}"
                    policy=FixturePolicy()
                    policy.load()
                    capture=CameraCapture(policy,args.out/(label+".jpg"),env,kind)
                    row=trial(eng,env,capture,seed,1200)
                    row["stage_trace"]=[[s["step"],s["stage"]] for s in row.pop("stages")]
                    row.update(asset=env.task.part(kind).part.part_id,kind=kind,variant=variant,split="external_probe_only",
                               image=label+".jpg", start_xyz_m=capture.start.tolist(),finish_xyz_m=env.part_pose(kind)[0].tolist(),
                               mass_kg=env.mass(kind),target_rgba=env.model.mat_rgba[mid].tolist(),
                               sliding_friction=env.model.geom_friction[geoms[0],0], collision_geoms=len(geoms))
                    if variant=="projectsim" and not np.isclose(row["mass_kg"],src["sidecar"]["mass_kg"],rtol=1e-5):
                        raise ValueError("Source mass changed")
                    report["runs"].append(row)
                    (args.out/"results.json").write_text(json.dumps(report,indent=2)+"\n")
                    print(label, row["success"], row["score"], row["steps"], flush=True)
            finally:
                env.close()
    return report


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for arg in ("sources","policy","weights","out"):
        p.add_argument("--"+arg,type=Path,required=True)
    p.add_argument("--engine",type=Path)
    evaluate(p.parse_args())
