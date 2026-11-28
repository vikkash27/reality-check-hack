"""CPU-only conversion of the public MJCF scene into metre-scale USD render assets."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image
from pxr import Gf, Tf, Usd, UsdGeom, UsdPhysics, UsdSemantics, Vt

from data_pipeline.sim.engine import load, provenance

TASK = "bolt_and_nut_to_fixture"
SEEDS = (10002, 10004, 10006, 10008)
ROLES = ("wrist", "left", "right")
CLASSES = ("background", "table", "pedestal", "arm", "gripper", "fixture",
           "small_bolt", "large_bolt", "nut", "washer")
SIZE = (640, 360)


def pose(pos, quat):
    return Gf.Matrix4d().SetRotate(Gf.Quatd(*map(float, quat))).SetTranslateOnly(Gf.Vec3d(*pos))


def set_pose(prim, matrix):
    xf = UsdGeom.Xformable(prim)
    ops = xf.GetOrderedXformOps()
    (ops[0] if ops else xf.AddTransformOp()).Set(matrix)


def mesh_arrays(m, i):
    start, count = m.mesh_vertadr[i], m.mesh_vertnum[i]
    first, faces = m.mesh_faceadr[i], m.mesh_facenum[i]
    return m.mesh_vert[start:start+count], m.mesh_face[first:first+faces]


def shape(stage, path, m, i, mj):
    kind = mj.mjtGeom(m.geom_type[i]).name.removeprefix("mjGEOM_")
    size = m.geom_size[i]
    if kind == "MESH":
        item = UsdGeom.Mesh.Define(stage, path)
        verts, faces = mesh_arrays(m, m.geom_dataid[i])
        item.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(verts))
        item.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(faces.flatten()))
        item.CreateFaceVertexCountsAttr(Vt.IntArray.FromNumpy(np.full(len(faces), 3, dtype=np.int32)))
        item.CreateSubdivisionSchemeAttr("none")
    elif kind == "BOX":
        item = UsdGeom.Cube.Define(stage, path)
        item.CreateSizeAttr(2.)
    elif kind in ("CYLINDER", "CAPSULE"):
        cls = UsdGeom.Cylinder if kind == "CYLINDER" else UsdGeom.Capsule
        item = cls.Define(stage, path)
        item.CreateAxisAttr("Z")
        item.CreateRadiusAttr(float(size[0]))
        item.CreateHeightAttr(2 * float(size[1]))
    else:
        raise ValueError(f"unsupported included geometry {i}: {kind}")
    set_pose(item, pose(m.geom_pos[i], m.geom_quat[i]))
    if kind == "BOX":
        item.AddScaleOp().Set(Gf.Vec3f(*size))
    return item, kind


def geom_class(m, i):
    body = m.body(int(m.geom_bodyid[i])).name
    if body == "world":
        name = m.geom(i).name
        if name.startswith("table"):
            return "table"
        if name.startswith("pedestal_"):
            return "pedestal"
        return None
    if body == "fixture":
        return "fixture"
    if body.startswith("part_clutter"):
        return "washer"
    if body.startswith("part_"):
        return body.removeprefix("part_")
    if body.startswith("gripper/"):
        return "gripper"
    return "arm"


def prototype(out, m, mj):
    stage = Usd.Stage.CreateNew(str(out / "prototype.usdc"))
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    root = UsdGeom.Xform.Define(stage, "/Cell")
    stage.SetDefaultPrim(root.GetPrim())
    bodies = ["/Cell"]
    for b in range(1, m.nbody):
        path = bodies[m.body_parentid[b]] + "/" + Tf.MakeValidIdentifier(m.body(b).name)
        UsdGeom.Xform.Define(stage, path)
        bodies.append(path)
    geom_ids = np.zeros(m.ngeom, dtype=np.uint8)
    counts = Counter()
    for i in range(m.ngeom):
        name = geom_class(m, i)
        if name is None:
            continue
        visible = m.geom_group[i] < 3
        collides = bool(m.geom_contype[i] or m.geom_conaffinity[i])
        if not (visible or collides):
            continue
        path = bodies[m.geom_bodyid[i]] + f"/g{i}_" + Tf.MakeValidIdentifier(m.geom(i).name or name)
        item, kind = shape(stage, path, m, i, mj)
        if visible:
            counts["visual:" + name] += 1
            geom_ids[i] = CLASSES.index(name)
            mat = m.geom_matid[i]
            rgba = m.mat_rgba[mat] if mat >= 0 else m.geom_rgba[i]
            item.CreateDisplayColorAttr([Gf.Vec3f(*map(float, rgba[:3]))])
            UsdSemantics.LabelsAPI.Apply(item.GetPrim(), "class").CreateLabelsAttr([name])
        else:
            item.CreateVisibilityAttr("invisible")
        if collides:
            counts["collision:" + name] += 1
            prim = item.GetPrim()
            UsdPhysics.CollisionAPI.Apply(prim)
            if kind == "MESH":
                UsdPhysics.MeshCollisionAPI.Apply(prim).CreateApproximationAttr("convexHull")
            prim.SetCustomDataByKey("mjContype", int(m.geom_contype[i]))
            prim.SetCustomDataByKey("mjConaffinity", int(m.geom_conaffinity[i]))
    cameras = {}
    for role in ROLES:
        c = m.camera(role).id
        path = bodies[m.cam_bodyid[c]] + "/cam_" + role
        camera = UsdGeom.Camera.Define(stage, path)
        camera.CreateClippingRangeAttr((float(m.stat.extent*m.vis.map.znear), 8.0))
        camera.CreateVerticalApertureAttr(20.)
        camera.CreateHorizontalApertureAttr(20.*SIZE[0]/SIZE[1])
        cameras[role] = path
    tcp = bodies[m.site_bodyid[m.site("gripperframe").id]] + "/tcp"
    site = m.site("gripperframe")
    set_pose(UsdGeom.Xform.Define(stage, tcp), pose(site.pos, site.quat))
    stage.GetRootLayer().Save()
    return bodies, cameras, tcp, geom_ids, dict(sorted(counts.items()))


def body_transform(m, d, b, mj):
    mocap = m.body_mocapid[b]
    if mocap >= 0:
        return pose(d.mocap_pos[mocap], d.mocap_quat[mocap])
    local = pose(m.body_pos[b], m.body_quat[b])
    for j in range(m.body_jntadr[b], m.body_jntadr[b]+m.body_jntnum[b]):
        adr = m.jnt_qposadr[j]
        if m.jnt_type[j] == mj.mjtJoint.mjJNT_FREE:
            return pose(d.qpos[adr:adr+3], d.qpos[adr+3:adr+7])
        if m.jnt_type[j] != mj.mjtJoint.mjJNT_HINGE:
            raise ValueError(f"unsupported joint {m.joint(j).name}")
        pivot = Gf.Vec3d(*m.jnt_pos[j])
        angle = np.degrees(d.qpos[adr] - m.qpos0[adr])
        turn = Gf.Rotation(Gf.Vec3d(*m.jnt_axis[j]), angle)
        local = (Gf.Matrix4d().SetTranslate(-pivot) * Gf.Matrix4d().SetRotate(turn)
                 * Gf.Matrix4d().SetTranslate(pivot) * local)
    return local


def export_seed(out, env, eng, seed, layout):
    bodies, cameras, tcp, geom_ids, _ = layout
    m, d, mj = env.model, env.data, eng.mujoco
    stage = Usd.Stage.CreateNew(str(out / f"seed_{seed}.usdc"))
    root = stage.DefinePrim("/Cell")
    root.GetReferences().AddReference("./prototype.usdc")
    stage.SetDefaultPrim(root)
    for b, path in enumerate(bodies[1:], start=1):
        set_pose(stage.GetPrimAtPath(path), body_transform(m, d, b, mj))
    # Unused clutter is normally below the table on a hidden shelf.
    for name, b in env.part_body.items():
        if name.startswith("clutter") and name not in env.active_clutter:
            UsdGeom.Imageable(stage.GetPrimAtPath(bodies[b])).MakeInvisible()
    for role, path in cameras.items():
        c = m.camera(role).id
        cam = UsdGeom.Camera.Get(stage, path)
        set_pose(cam, pose(m.cam_pos[c], m.cam_quat[c]))
        cam.CreateFocalLengthAttr(10. / np.tan(np.radians(m.cam_fovy[c])/2))
    stage.GetRootLayer().Save()
    # USD composes parent-relative hinge transforms; compare with independent mj_forward.
    mj.mj_forward(m, d)
    cache = UsdGeom.XformCache()
    def check(path, xyz, rot):
        transform = np.array(cache.GetLocalToWorldTransform(stage.GetPrimAtPath(path))).T
        return dict(position_error_m=float(np.linalg.norm(transform[:3, 3] - xyz)),
                    max_rotation_element_error=float(np.max(np.abs(transform[:3,:3] - rot.reshape(3,3)))))
    errors = {m.body(b).name: check(path, d.xpos[b], d.xmat[b]) for b, path in enumerate(bodies)}
    errors["gripperframe"] = check(tcp, d.site_xpos[env.tip], d.site_xmat[env.tip])
    for role, path in cameras.items():
        c = m.camera(role).id
        errors["camera_" + role] = check(path, d.cam_xpos[c], d.cam_xmat[c])
    if max(max(row.values()) for row in errors.values()) > 1e-8:
        raise ValueError(f"FK mismatch at seed {seed}: {errors}")
    # Per-pixel reference from the participant renderer; discard unrelated room/sky.
    with mj.Renderer(m, height=SIZE[1], width=SIZE[0]) as renderer:
        renderer.enable_segmentation_rendering()
        for role in ROLES:
            renderer.update_scene(d, camera=role)
            ids, types = renderer.render().transpose(2, 0, 1)
            mask = np.zeros(ids.shape, np.uint8)
            keep = types == int(mj.mjtObj.mjOBJ_GEOM)
            mask[keep] = geom_ids[ids[keep]]
            Image.fromarray(mask).save(out / f"reference_{seed}_{role}.png")
    return dict(seed=seed, reset_arm_rad=d.qpos[:6].tolist(), clutter=list(env.active_clutter),
                tcp_xyz_m=d.site_xpos[env.tip].tolist(), fk=errors)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--engine-dir", type=Path)
    args = p.parse_args()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    eng = load(args.engine_dir)
    env = eng.TabletopEnv(TASK)
    env.render = False
    layout = prototype(out, env.model, eng.mujoco)
    records = []
    for seed in SEEDS:
        env.reset(seed)
        eng.mujoco.mj_forward(env.model, env.data)
        records.append(export_seed(out, env, eng, seed, layout))
    files = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(out.iterdir())}
    metadata = dict(task=TASK, engine=provenance(eng), usd=Usd.GetVersion(), seeds=records,
                    roles=ROLES, size=SIZE, classes=CLASSES, counts=layout[-1],
                    cameras={r:path.removeprefix("/Cell") for r,path in layout[1].items()},
                    shoulder_path=layout[0][env.model.body("shoulder_link").id].removeprefix("/Cell"),
                    files=files)
    (out / "manifest.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(f"Prepared {len(records)} seeds, {sum(filesize.stat().st_size for filesize in out.iterdir())} bytes")


if __name__ == "__main__":
    main()
