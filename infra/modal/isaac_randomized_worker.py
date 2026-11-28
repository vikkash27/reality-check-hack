"""Isaac Sim worker for paired appearance supervision in calibrated transfer-world scenes."""
import hashlib
import json
from pathlib import Path
import random
from time import monotonic
from zipfile import ZIP_DEFLATED, ZipFile

ROOT = Path("/tmp/rc-workcell")
MASTER = 20261128
TICKS = 6


def material(seed, variant):
    rng = random.Random(f"{MASTER}/{seed}/{variant}")
    if variant == "warm":
        return [rng.uniform(.25,.44),rng.uniform(.16,.26),rng.uniform(.08,.14)], rng.uniform(.65,.89)
    return [rng.uniform(.10,.19),rng.uniform(.21,.31),rng.uniform(.27,.43)], rng.uniform(.26,.52)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def main():
    from base_render import capture, emit, gpu
    from isaacsim import SimulationApp
    launch = monotonic()
    emit("board",identity=gpu("name,driver_version,memory.total,memory.used"))
    kit = SimulationApp({"headless":True,"width":640,"height":360,"multi_gpu":False,"renderer":"RaytracedLighting",
                         "extra_args":["--/app/telemetry/enabled=false"]})
    emit("kit_ready",elapsed_s=monotonic()-launch)
    try:
        import numpy as np
        import omni.replicator.core as rep
        import omni.usd
        from PIL import Image
        from pxr import Gf, UsdGeom, UsdLux, UsdShade
        manifest = json.loads((ROOT/"manifest.json").read_text())
        output = ROOT / "paired"
        output.mkdir()
        records = []
        profiles = {
            "warm":{"color":[1.,.83,.68],"dome":750.,"sun":1900.,"rotation":[18.,-38.,22.]},
            "cool":{"color":[.72,.86,1.],"dome":480.,"sun":1100.,"rotation":[38.,22.,-35.]},
        }
        stage = omni.usd.get_context().get_stage()
        UsdGeom.SetStageMetersPerUnit(stage,1.)
        UsdGeom.SetStageUpAxis(stage,UsdGeom.Tokens.z)
        dome = UsdLux.DomeLight.Define(stage,"/World/Dome")
        sun = UsdLux.DistantLight.Define(stage,"/World/Key")
        rotate = sun.AddRotateXYZOp()
        materials = {}
        rep.orchestrator.set_capture_on_play(False)
        def tick():
            rep.orchestrator.step(rt_subframes=1,delta_time=0.)
        for count in (4,8):
            products = {}
            cells = manifest["cases"][:count]
            for i, case in enumerate(cells):
                seed = case["seed"]
                prefix = f"/World/Cell{i}"
                if seed not in materials:
                    cell = UsdGeom.Xform.Define(stage,prefix)
                    cell.GetPrim().GetReferences().AddReference(str(ROOT/f"seed_{seed}.usdc"))
                    cell.AddTranslateOp().Set(Gf.Vec3d(25.*i,0.,0.))
                    table = UsdShade.Material.Define(stage,prefix+"/Appearance/Table")
                    shader = UsdShade.Shader.Define(stage,prefix+"/Appearance/Table/Surface")
                    from pxr import Sdf, Usd
                    shader.CreateIdAttr("UsdPreviewSurface")
                    color = shader.CreateInput("diffuseColor",Sdf.ValueTypeNames.Color3f)
                    roughness = shader.CreateInput("roughness",Sdf.ValueTypeNames.Float)
                    table.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(),"surface")
                    bound = 0
                    for prim in Usd.PrimRange(cell.GetPrim()):
                        labels = prim.GetAttribute("semantics:labels:class")
                        if labels and "table" in (labels.Get() or []):
                            UsdShade.MaterialBindingAPI.Apply(prim).Bind(table)
                            bound += 1
                    materials[seed] = (color,roughness,bound)
                for role in manifest["roles"]:
                    path = prefix + case["cameras"][role]["path"]
                    if not stage.GetPrimAtPath(path).IsA(UsdGeom.Camera):
                        raise ValueError(path)
                    rp = rep.create.render_product(path,tuple(manifest["size"]))
                    rgb = rep.AnnotatorRegistry.get_annotator("rgb")
                    sem = rep.AnnotatorRegistry.get_annotator("semantic_segmentation",init_params={"colorize":False,"semanticTypes":["class"]})
                    rgb.attach([rp])
                    sem.attach([rp])
                    products[seed,role] = (rp,rgb,sem)
            for variant, light in profiles.items():
                dome.CreateIntensityAttr().Set(light["dome"])
                sun.CreateIntensityAttr().Set(light["sun"])
                sun.CreateColorAttr().Set(Gf.Vec3f(*light["color"]))
                rotate.Set(Gf.Vec3f(*light["rotation"]))
                for case in cells:
                    rgb,rough = material(case["seed"],variant)
                    color,roughness,_ = materials[case["seed"]]
                    color.Set(Gf.Vec3f(*rgb))
                    roughness.Set(rough)
                emit("warmup",environments=count,camera_products=len(products),variant=variant)
                for _ in range(5):
                    tick()
                start = monotonic()
                for _ in range(TICKS):
                    tick()
                    frames = capture(products)
                elapsed = monotonic()-start
                emitted = 0
                if count == 8:
                    for case in cells:
                        seed = case["seed"]
                        directory = output / case["split"] / case["case_id"] / variant
                        directory.mkdir(parents=True)
                        views = {}
                        for role in manifest["roles"]:
                            rgb,raw,labels = frames[seed,role]
                            mask = np.zeros(raw.shape,np.uint8)
                            for key, attrs in labels.items():
                                name = attrs.get("class","") if isinstance(attrs,dict) else attrs
                                if name in manifest["classes"]:
                                    mask[raw==int(key)] = manifest["classes"].index(name)
                                elif str(name).lower() not in {"","background","unlabelled","unlabeled"}:
                                    raise ValueError(f"Unknown label {name}")
                            if np.std(rgb)<1 or np.unique(mask).size<3:
                                raise ValueError(f"Empty camera {seed} {role}: {labels}")
                            paths = {}
                            for suffix, array in (("rgb",rgb),("class",mask)):
                                dest = directory/f"{role}_{suffix}.png"
                                Image.fromarray(array).save(dest)
                                paths[suffix] = {"path":str(dest.relative_to(output)),"file_sha256":digest(dest.read_bytes())}
                            ref = np.array(Image.open(ROOT/f"reference_{seed}_{role}.png"))
                            by_class = {}
                            for idx,name in enumerate(manifest["classes"][1:],1):
                                union = np.count_nonzero((mask==idx)|(ref==idx))
                                if union:
                                    by_class[name] = [int(np.count_nonzero((mask==idx)&(ref==idx))),int(union)]
                            views[role] = dict(paths=paths,reference_intersection_union=by_class)
                        records.append(dict(sample_id=f"{case['case_id']}/{variant}",parent_id=case["parent_id"],split=case["split"],
                                            seed=seed,capture_id=f"8/{variant}/{TICKS}",variant=variant,kind="static_perception",
                                            appearance=dict(illumination=light,table=material(seed,variant),table_prims=materials[seed][2]),
                                            instruction=case["instruction"],proprio=case["proprio"],cameras=case["cameras"],views=views))
                        emitted += 1
                emit("measurement",environments=count,camera_products=len(products),variant=variant,steps=TICKS,
                     captured_triplets=count*TICKS,elapsed_s=elapsed,triplets_per_s=count*TICKS/elapsed,
                     sampled_vram_mib=int(gpu("memory.used")),sampled_util_pct=int(gpu("utilization.gpu")),saved_triplets=emitted)
            for rp,rgb,sem in products.values():
                rgb.detach([rp])
                sem.detach([rp])
                rp.destroy()
        metadata = dict(version=manifest["version"],master_seed=MASTER,roles=manifest["roles"],classes=manifest["classes"],
                        size=manifest["size"],records=records,upstream=manifest["upstream"],engine=manifest["engine"])
        (output/"dataset.json").write_text(json.dumps(metadata,indent=2)+"\n")
        with ZipFile(ROOT/"samples.zip","w",compression=ZIP_DEFLATED,compresslevel=2) as archive:
            for path in sorted(output.rglob("*")):
                if path.is_file():
                    archive.write(path,path.relative_to(output))
        emit("complete",parents=len(manifest["cases"]),triplets=len(records),images=3*len(records),masks=3*len(records))
    finally:
        kit.close()


if __name__ == "__main__":
    main()
