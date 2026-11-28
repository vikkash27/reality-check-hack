"""Build metre-scale, local grey-kit derivatives of two pinned Project Sim USD meshes."""
import argparse
from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import urlopen

import numpy as np

from data_pipeline.projectsim_transfer.assets import BASE, REV


@dataclass(frozen=True)
class Source:
    package: str
    geometry: str
    sha256: str

    @property
    def path(self):
        return f"packages/{self.package}/simready_usd/geometry/{self.geometry}.usdc"


SOURCES = {
    "washer": Source("washer_iso7089_m30_brass", "washer_iso7089_m30",
                     "104f117c82d772e9946517e78f6655395331bd1404bd99e22b72f0da37bfbd90"),
    "nut": Source("nut_iso4032_m24x3_nylon", "nut_iso4032_m24x3",
                  "bccef4b9e73d6da745e72a87a7cb979859e111f5e51e141ca8f1af4ac6590555"),
}

# Washer diameter, bore diameter, height in mm. Nut across flats, height in mm
# and ratio of the source's measured outer corner chamfer depth.
WASHERS = {"washer_wide_rim": (60., 31., 2.5), "washer_narrow_rim": (58., 36., 3.4)}
NUTS = {"nut_shallow_chamfer": (35., 20., 0.65), "nut_deep_chamfer": (36., 21., 1.6)}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def mesh(source, cache, temp):
    from pxr import Usd, UsdGeom

    path = cache / source.path
    if not path.exists():
        path = temp / (source.geometry + ".usdc")
        with urlopen(BASE + source.path, timeout=60) as response:
            path.write_bytes(response.read(8_000_000))
    if sha(path) != source.sha256:
        raise ValueError(f"Pinned source checksum mismatch for {source.package}")
    stage = Usd.Stage.Open(str(path))
    if UsdGeom.GetStageUpAxis(stage) != "Z" or UsdGeom.GetStageMetersPerUnit(stage) != 1:
        raise ValueError("Expected a metre-scale Z-up geometry layer")
    visual = UsdGeom.Mesh.Get(stage, "/part/visual")
    transform = UsdGeom.XformCache().GetLocalToWorldTransform(visual.GetPrim())
    points = np.array([transform.Transform(p) for p in visual.GetPointsAttr().Get()])
    counts = np.array(visual.GetFaceVertexCountsAttr().Get())
    if not np.all(counts == 3):
        raise ValueError("Expected pinned triangulated visual")
    faces = np.array(visual.GetFaceVertexIndicesAttr().Get()).reshape(-1, 3)
    points[:, 2] -= (points[:, 2].min() + points[:, 2].max()) / 2
    return points, faces


def washer(points, outside, bore, height):
    radius = np.linalg.norm(points[:, :2], axis=1)
    new_radius = np.interp(radius, [radius.min(), radius.max()], [bore / 2000, outside / 2000])
    points[:, :2] *= (new_radius / radius)[:, None]
    points[:, 2] *= height / (1000 * np.ptp(points[:, 2]))
    r = np.linalg.norm(points[:, :2], axis=1)
    return {"outside_mm": 2000 * r.max(), "bore_mm": 2000 * r.min(),
            "radial_rim_mm": 1000 * np.ptp(r)}


def nut(points, flats, height, chamfer_ratio):
    # Corner vertices mark where the bevel meets the vertical hex sides.
    # Stretch each axial end band to change chamfer depth; preserve face planes.
    radius = np.linalg.norm(points[:, :2], axis=1)
    corners = radius > 0.999 * radius.max()
    half = points[:, 2].max()
    corner_z = np.median(abs(points[corners, 2]))
    bevel = (half - corner_z) * chamfer_ratio
    z = points[:, 2]
    points[:, 2] = np.sign(z) * np.interp(abs(z), [0, corner_z, half], [0, half - bevel, half])
    points[:, 2] *= height / (1000 * np.ptp(points[:, 2]))
    points[:, :2] *= flats / (1000 * np.ptp(points[:, 1]))
    # The participant nut frame has the +/-X axis normal to a pair of flats.
    c, s = np.cos(np.pi / 6), np.sin(np.pi / 6)
    points[:, :2] = points[:, :2] @ np.array([[c, s], [-s, c]])
    return {"across_flats_mm": 1000 * np.ptp(points[:, 0]),
            "chamfer_depth_mm": 1000 * (points[:, 2].max() - np.median(abs(points[corners, 2]))),
            "bore_vertex_diameter_mm": 2000 * np.linalg.norm(points[:, :2], axis=1).min()}


def build(output, cache):
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    with TemporaryDirectory(dir=output.parent) as staging:
        temp = Path(staging)
        assets = temp / "assets"
        assets.mkdir()
        for kind, source in SOURCES.items():
            original, faces = mesh(source, cache, temp)
            variants, warp = (WASHERS, washer) if kind == "washer" else (NUTS, nut)
            for name, parameters in variants.items():
                points = original.copy()
                dimensions = warp(points, *parameters)
                dimensions["thickness_mm"] = 1000 * np.ptp(points[:, 2])
                path = assets / (name + ".obj")
                with path.open("w") as stream:
                    np.savetxt(stream, points, fmt="v %.10g %.10g %.10g")
                    np.savetxt(stream, faces + 1, fmt="f %d %d %d")
                rows.append(dict(id=name, kind=kind, source=source.package, mesh=path.name,
                                 sha256=sha(path), vertices=len(points), triangles=len(faces),
                                 dimensions=dimensions, bounds_m=[points.min(0).tolist(), points.max(0).tolist()]))
        record = dict(origin="local_catalog_derivative", upstream_revision=REV,
                      attribution="SimReady Hardware by Project Sim (Kaedim), CC BY 4.0",
                      license_url="https://creativecommons.org/licenses/by/4.0/",
                      sources={k: dict(**asdict(v), url=BASE + v.path) for k, v in SOURCES.items()}, assets=rows)
        (assets / "assets.json").write_text(json.dumps(record, indent=2, allow_nan=False) + "\n")
        assets.rename(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--cache", type=Path, default=Path(".local/projectsim-transfer/v1/sources"))
    args = parser.parse_args()
    build(args.output, args.cache)
