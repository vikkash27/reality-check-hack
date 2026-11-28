"""Fetch two preselected, pinned source packages and convert their actual USD meshes to metres."""
import argparse
import hashlib
import json
from pathlib import Path
from urllib.request import urlopen

REV = "827f45cdffe63ae699351fdba58c50de73e4d40a"
BASE = "https://huggingface.co/datasets/projectsim/simready-hardware/resolve/" + REV + "/"
ASSETS = {"bolt_iso4017_m27x3_l80_aluminum": ("bolt_iso4017_m27x3_l80","aluminum"),
          "washer_iso7089_m30_brass": ("washer_iso7089_m30","brass")}


def fetch(root):
    paths = ["catalog.json"]
    for key, (stem, material) in ASSETS.items():
        prefix = f"packages/{key}/simready_usd/"
        paths.extend(prefix + s for s in (key+".json", key+".usd", "geometry/"+stem+".usdc",
                                         "materials/"+material+".usda"))
    files = {}
    for name in paths:
        path = root / name
        if not path.exists():
            with urlopen(BASE+name,timeout=30) as response:
                data = response.read(3_000_001)
            if len(data) > 3_000_000:
                raise ValueError("Unexpectedly large asset")
            path.parent.mkdir(parents=True,exist_ok=True)
            path.write_bytes(data)
        files[name] = hashlib.sha256(path.read_bytes()).hexdigest()
    recorded = Path(__file__).with_name("evidence") / "assets.json"
    if recorded.exists() and files != json.loads(recorded.read_text())["sha256"]:
        raise ValueError("Source bytes differ from the two pinned, verified packages")
    return files


def convert(root, key):
    import numpy as np
    from pxr import Usd, UsdGeom
    stem, material = ASSETS[key]
    path = root / "packages" / key / "simready_usd"
    sidecar = json.loads((path/(key+".json")).read_text())
    stage = Usd.Stage.Open(str(path/(key+".usd")))
    scale = UsdGeom.GetStageMetersPerUnit(stage)
    xforms = UsdGeom.XformCache()
    points, faces = [], []
    for prim in stage.Traverse():
        if not prim.IsA(UsdGeom.Mesh):
            continue
        mesh = UsdGeom.Mesh(prim)
        if UsdGeom.Imageable(prim).ComputePurpose() not in ("default","render"):
            continue
        transform = xforms.GetLocalToWorldTransform(prim)
        vertices = np.array([list(transform.Transform(p)) for p in mesh.GetPointsAttr().Get()])*scale
        offset = len(points)
        points.extend(vertices)
        indices = list(mesh.GetFaceVertexIndicesAttr().Get())
        i = 0
        for count in mesh.GetFaceVertexCountsAttr().Get():
            poly = indices[i:i+count]
            faces.extend((offset+poly[0]+1,offset+poly[j]+1,offset+poly[j+1]+1) for j in range(1,count-1))
            i += count
    vertices = np.array(points)
    if not len(vertices) or not faces or str(UsdGeom.GetStageUpAxis(stage)) != 'Z':
        raise ValueError("Missing expected Z-up visual mesh")
    lo, hi = vertices.min(axis=0), vertices.max(axis=0)
    mid = (hi+lo)/2
    centered = vertices-mid
    # Source bolts run along Z, positive toward the head. The pack uses X for the same direction.
    rotation = np.array([[0.,0.,1.],[1.,0.,0.],[0.,1.,0.]]) if sidecar["part"]["kind"]=="bolt" else np.eye(3)
    vertices = centered @ rotation.T
    obj = root/(key+".obj")
    with obj.open("w") as f:
        for x,y,z in vertices:
            f.write(f"v {x:.10g} {y:.10g} {z:.10g}\n")
        for a,b,c in faces:
            f.write(f"f {a} {b} {c}\n")
    return dict(key=key, unit_scale_m=scale, bounds_source_m=[lo.tolist(),hi.tolist()],
                source_center_m=mid.tolist(), body_rotation=rotation.tolist(), vertices=len(vertices),
                triangles=len(faces), obj_sha256=hashlib.sha256(obj.read_bytes()).hexdigest(),sidecar=sidecar)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    args=p.parse_args()
    hashes=fetch(args.root)
    document=dict(revision=REV,sha256=hashes,parts=[convert(args.root,k) for k in ASSETS])
    (args.root/"assets.json").write_text(json.dumps(document,indent=2)+"\n")

if __name__=="__main__":
    main()
