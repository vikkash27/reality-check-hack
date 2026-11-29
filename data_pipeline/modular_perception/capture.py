"""Immutable current + goal RGB, instance masks, calibration and fixture pose labels.

No installed SDK is shadowed. Import rc_engine from the pinned organiser engine.
The raster masks are authoritative; YOLO polygons cannot encode interior holes.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict
from hashlib import sha256
import json
import os
from pathlib import Path
import shutil
import tempfile
import time

import numpy as np
from PIL import Image

CAMERAS = ("wrist", "left", "right")
CLASSES = ("bolt_m16x50", "bolt_m24x70", "bolt_m30x100",
           "nut_m12", "nut_m16", "nut_m20", "nut_m24", "nut_m30", "nut_m36",
           "washer_m12", "washer_m16", "washer_m20", "washer_m33", "fixture")
PACK_REVISION = "60b22acaa2deda6b93b18d8af04e178f62a7c561"
SCHEMA = "modular-perception-v1"
WIDTH, HEIGHT = 640, 360


def json_value(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    raise TypeError(f"Unsupported metadata type: {type(value).__name__}")


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False,
                      default=json_value).encode()


def digest(value):
    return sha256(canonical(value)).hexdigest()


def write_json(path, value):
    Path(path).write_bytes(canonical(value) + b"\n")


def parent_split(task_hash, seed):
    """All views, goals, profiles and future augmentations of a parent stay together."""
    if 900000 <= seed <= 900199:
        return "test"
    bucket = int(digest([task_hash, int(seed)])[:8], 16) % 100
    return "train" if bucket < 80 else "val" if bucket < 90 else "test"


def fixture_anchors(spec):
    """14 virtual landmarks in fixture-local metres; holes/pockets at mouth plane.

    Corner order: (-x,-y), (+x,-y), (+x,+y), (-x,+y). Features sorted by id.
    Tray points are inner aperture corners at wall-top height, not its floor.
    """
    def corners(x, y, z):
        return [[x[0], y[0], z], [x[1], y[0], z], [x[1], y[1], z], [x[0], y[1], z]]
    block, tray = spec["block"], spec["tray"]
    names = [f"block_top_{i}" for i in range(4)]
    points = corners(block["x"], block["y"], block["top_z"])
    for group in ("bores", "hex_pockets"):
        for feature in sorted(spec[group], key=lambda f: f["id"]):
            names.append(feature["id"])
            points.append([*feature["xy"], block["top_z"]])
    names += [f"tray_inner_{i}" for i in range(4)]
    points += corners(tray["inner_x"], tray["inner_y"], tray["wall_top_z"])
    if len(names) != 14:
        raise ValueError("Expected 4 block, 3 bore, 3 pocket, 4 tray landmarks")
    return names, np.asarray(points, dtype=float) * .001


def camera_projection(model, data, view, points):
    """MuJoCo camera looks down -Z, +Y up; output pixel-centre coordinates."""
    index = model.camera(view).id
    rotation = data.cam_xmat[index].reshape(3, 3)
    origin = data.cam_xpos[index]
    focal = HEIGHT / (2 * np.tan(np.deg2rad(model.cam_fovy[index]) / 2))
    intrinsics = np.array([[focal, 0, (WIDTH - 1) / 2],
                           [0, focal, (HEIGHT - 1) / 2], [0, 0, 1]])
    cv_rotation = np.diag([1., -1., -1.]) @ rotation.T
    cv_translation = -cv_rotation @ origin
    camera_points = np.asarray(points) @ cv_rotation.T + cv_translation
    depth = camera_points[:, 2]
    pixels = np.zeros((len(points), 2))
    good = depth > 0
    pixels[good] = camera_points[good, :2] / depth[good, None] * focal + intrinsics[:2, 2]
    return pixels, depth, dict(K=intrinsics.tolist(), world_to_camera_R=cv_rotation.tolist(),
                              world_to_camera_t=cv_translation.tolist(),
                              camera_position_world=origin.tolist(), width=WIDTH, height=HEIGHT,
                              convention="OpenCV +Z forward,+Y down; pixel centres")


def keypoint_visibility(pixels, distances, depth_image, tolerance_m=.003):
    """0 out of frame/behind; 1 occluded; 2 line-of-sight to virtual landmark.

    Virtual bore/pocket centres do not lie on a surface. A farther depth is clear;
    a rendered surface >3mm in front occludes. This includes parts in filled seats.
    """
    output = []
    for (x, y), depth in zip(pixels, distances):
        inside = depth > 0 and 0 <= x <= WIDTH - 1 and 0 <= y <= HEIGHT - 1
        if not inside:
            output.append(0)
        else:
            surface = float(depth_image[int(round(y)), int(round(x))])
            output.append(2 if surface + tolerance_m >= depth else 1)
    return output


def object_registry(env):
    """Map every geom of an active part or fixture descendant to one instance."""
    model = env.model
    active = [entry.name for entry in env.task.parts] + list(env.active_clutter)
    registry = []
    for name in active:
        entry = env._parts[name]
        asset = entry.part.part_id
        if asset not in CLASSES:
            raise ValueError(f"Unmapped part class {asset}; do not silently drop labels")
        registry.append(dict(instance_id=len(registry) + 1, name=name, class_id=CLASSES.index(asset),
                             class_name=asset, body_id=int(env.part_body[name]),
                             role="task" if name in {p.name for p in env.task.parts} else "clutter"))
    registry.append(dict(instance_id=len(registry) + 1, name="fixture", class_id=13,
                         class_name="fixture", body_id=int(model.body("fixture").id), role="fixture"))
    geom_map = {}
    for obj in registry:
        descendants = {obj["body_id"]}
        for body in range(model.nbody):
            if int(model.body_parentid[body]) in descendants:
                descendants.add(body)
        geoms = [g for g in range(model.ngeom) if int(model.geom_bodyid[g]) in descendants]
        obj["geom_ids"] = geoms
        for geom in geoms:
            if geom in geom_map:
                raise ValueError("Overlapping instance geom ownership")
            geom_map[geom] = obj["instance_id"]
    return registry, geom_map


def joined_polygon(mask):
    """YOLO exterior polygon; connect disconnected visible islands with zero-area bridges."""
    import cv2
    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    paths = [c.reshape(-1, 2) for c in contours if len(c) >= 3]
    if not paths:
        return None
    paths.sort(key=lambda c: -abs(cv2.contourArea(c)))
    polygon = paths.pop(0)
    for path in paths:
        # Nearest pair, bounded in memory by processing a contour vertex at a time.
        best = (float("inf"), 0, 0)
        for i, vertex in enumerate(polygon):
            distances = np.sum((path - vertex) ** 2, axis=1)
            j = int(distances.argmin())
            best = min(best, (int(distances[j]), i, j))
        _, i, j = best
        island = np.concatenate([path[j:], path[:j + 1]])
        polygon = np.concatenate([polygon[:i + 1], island, polygon[i:]])
    return polygon


def task_environment(task, packdir):
    from rc_engine.tasks.tabletop import TableTask, TabletopEnv, TASKS
    from rc_engine.tasks.variation import load_eval_profile
    root = Path(packdir).resolve()
    if isinstance(task, dict):
        entry = task
    elif str(task) in TASKS:
        entry = None
    else:
        path = Path(str(task))
        candidates = [path] if path.is_file() else sorted(root.glob("*.json"))
        entry = None
        for path in candidates:
            doc = json.loads(path.read_text())
            entries = doc.get("tasks", [doc]) if isinstance(doc, dict) else []
            entry = next((item for item in entries if item.get("task_id") == str(task)), None)
            if entry is None and Path(str(task)).is_file() and len(entries) == 1:
                entry = entries[0]
            if entry is not None:
                root = path.parent
                break
        if entry is None:
            raise ValueError(f"Task {task!r} missing from {root}")
    load_eval_profile(root)
    if entry is None:
        env = TabletopEnv(str(task))
        from rc_engine.tasks import tabletop
        source = Path(tabletop.__file__).parent.parent / "assets" / "tasks" / f"{task}.json"
        task_doc = json.loads(source.read_text())
    else:
        env = TabletopEnv(TableTask.from_pack(entry, root))
        task_doc = entry
    return env, task_doc


def capture_frame(env, data, view, registry, geom_map, anchors, names, root, stem, split, *, support_labels=False):
    import mujoco
    renderer = env._renderer(WIDTH, HEIGHT)
    renderer.update_scene(data, camera=view)
    renderer.scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = True
    rgb = renderer.render().copy()
    renderer.enable_segmentation_rendering()
    try:
        segment = renderer.render().copy()
    finally:
        renderer.disable_segmentation_rendering()
    renderer.enable_depth_rendering()
    try:
        depth = renderer.render().copy()
    finally:
        renderer.disable_depth_rendering()
    instance = np.zeros((HEIGHT, WIDTH), np.uint16)
    is_geom = segment[:, :, 1] == int(mujoco.mjtObj.mjOBJ_GEOM)
    for geom, value in geom_map.items():
        instance[is_geom & (segment[:, :, 0] == geom)] = value
    fixture = registry[-1]
    body = fixture["body_id"]
    world = anchors @ data.xmat[body].reshape(3, 3).T + data.xpos[body]
    pixels, distance, calibration = camera_projection(env.model, data, view, world)
    visibility = keypoint_visibility(pixels, distance, depth)
    image_path = f"images/{split}/{stem}.png"
    mask_path = f"masks/{stem}.png"
    Image.fromarray(rgb).save(root / "segment" / image_path)
    # Pose images share identical RGB bytes, no re-render/re-encode.
    shutil.copyfile(root / "segment" / image_path, root / "pose" / image_path)
    Image.fromarray(instance).save(root / mask_path)
    objects, seg_lines, pose_lines = [], [], []
    for obj in registry:
        binary = instance == obj["instance_id"]
        ys, xs = np.where(binary)
        annotation = dict(obj, visible_pixels=int(len(xs)), world_position=data.xpos[obj["body_id"]].tolist(),
                          world_rotation=data.xmat[obj["body_id"]].reshape(3, 3).tolist())
        if len(xs):
            box = [int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1]
            annotation["bbox_xyxy"] = box
            polygon = joined_polygon(binary)
            if polygon is not None:
                xy = polygon / np.array([WIDTH, HEIGHT])
                seg_lines.append(str(obj["class_id"]) + " " + " ".join(f"{n:.8f}" for n in xy.flat))
            if obj["role"] == "fixture":
                x0, y0, x1, y1 = box
                values = [0, (x0 + x1) / (2 * WIDTH), (y0 + y1) / (2 * HEIGHT),
                          (x1 - x0) / WIDTH, (y1 - y0) / HEIGHT]
                for (x, y), visible in zip(pixels, visibility):
                    values.extend([float(x / WIDTH) if visible else 0.,
                                   float(y / HEIGHT) if visible else 0., int(visible)])
                pose_lines.append(" ".join(str(v) for v in values))
        objects.append(annotation)
    for kind, lines in (("segment", seg_lines), ("pose", pose_lines)):
        (root / kind / "labels" / split / f"{stem}.txt").write_text("\n".join(lines) + ("\n" if lines else ""))
    fixture_kp = dict(names=names, fixture_local_m=anchors.tolist(), world_m=world.tolist(),
                      xy=pixels.tolist(), camera_depth_m=distance.tolist(), visibility=visibility)
    support = []
    if support_labels:
        from .support_labels import support_annotations, yolo_support_rows
        support = support_annotations(env, data, view, registry, instance, depth, fixture_kp)
        shutil.copyfile(root / "segment" / image_path, root / "pose_support" / image_path)
        (root / "pose_support" / "labels" / split / f"{stem}.txt").write_text("\n".join(yolo_support_rows(support)) + "\n")
    annotation = dict(image="segment/" + image_path, instance_mask=mask_path,
                timestamp_sim_s=float(data.time), camera=calibration, objects=objects,
                keypoints=dict(names=names, fixture_local_m=anchors.tolist(), world_m=world.tolist(),
                               xy=pixels.tolist(), camera_depth_m=distance.tolist(), visibility=visibility))
    if support_labels:
        annotation["support_instances"] = support
    return annotation


def render_shard(task, seeds, profile, packdir, output, *, split=None, heldout_rooms=("office",), room=None, support_labels=False, parent_splits=None):
    """Render an atomic, immutable shard; packdir is a custom task-pack root.

    The organiser engine itself must be installed/on PYTHONPATH. profile accepts
    public, nominal, or eval (only with a mounted profiles/eval.json). Never
    substitute public for an unavailable eval profile. Returns manifest dict.
    """
    import mujoco
    import rc_engine
    started = time.monotonic()
    if split not in (None, "train", "val", "test"):
        raise ValueError("split must be train, val, test or None")
    seeds = list(map(int, seeds))
    if not seeds or len(set(seeds)) != len(seeds) or any(seed < 0 for seed in seeds):
        raise ValueError("seeds must be nonempty, unique, nonnegative integers")
    output = Path(output).resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    lock = Path(str(output) + ".lock")
    lock.mkdir()  # prevents concurrent overwrite, including retries of a completed shard
    temporary = None
    env = None
    try:
        if output.exists():
            raise FileExistsError(f"Immutable shard already exists: {output}")
        temporary = Path(tempfile.mkdtemp(prefix=f".{output.name}.partial-", dir=output.parent))
        for kind in ("segment", "pose"):
            for folder_split in ("train", "val", "test"):
                for folder in ("images", "labels"):
                    (temporary / kind / folder / folder_split).mkdir(parents=True)
        if support_labels:
            for subset in ("train", "val", "test"):
                for folder in ("images", "labels"):
                    (temporary / "pose_support" / folder / subset).mkdir(parents=True)
        (temporary / "masks").mkdir()
        env, task_doc = task_environment(task, packdir)
        env.configure_episode("three_view", 1200, None)
        env.render = False  # avoid nominal renders; we explicitly render each exact role
        task_hash = digest(task_doc)
        records = []
        for seed in seeds:
            options = {"profile": profile}
            if room is not None:
                options["room"] = room
            env.reset(seed, options=options)
            registry, geom_map = object_registry(env)
            from rc_engine.tasks.fixture import FIXTURE_SPEC
            names, anchors = fixture_anchors(env.task.fixture_spec or FIXTURE_SPEC)
            parent = digest([task_hash, seed])[:24]
            assigned_split = ("test" if 900000 <= seed <= 900199 else
                              "val" if env.episode.room in heldout_rooms else
                              split or parent_split(task_hash, seed))
            if parent_splits is not None:
                assigned_split = parent_splits[parent]
                if env.episode.room in heldout_rooms and assigned_split == "train":
                    raise ValueError("Office parent cannot move to train")
            frames = []
            for role, data in (("current", env.data), ("goal", env._goal_data)):
                for view in CAMERAS:
                    stem = f"{parent}-{profile}-{role}-{view}"
                    frame = capture_frame(env, data, view, registry, geom_map, anchors, names,
                                          temporary, stem, assigned_split, support_labels=support_labels)
                    frames.append(dict(frame, role=role, view=view, parent_id=parent, split=assigned_split))
            records.append(dict(parent_id=parent, seed=seed, task_id=env.task.task_id,
                                profile=profile, split=assigned_split, variant=env.variant,
                                instruction=env.episode.instruction, episode=asdict(env.episode), frames=frames))
        write_json(temporary / "records.json", records)
        write_json(temporary / "task.json", task_doc)
        for kind in ("segment", "pose"):
            config = dict(train="images/train", val="images/val", test="images/test",
                          names=list(CLASSES) if kind == "segment" else ["fixture"])
            if kind == "pose":
                config.update(kpt_shape=[14, 3], flip_idx=list(range(14)))
            # JSON is valid YAML. Absolute path avoids Ultralytics datasets_dir relocation.
            config["path"] = str(output / kind)
            write_json(temporary / kind / "data.yaml", config)
        if support_labels:
            from .support_labels import SUPPORT_CLASSES, EXTRA_KEYPOINT_NAMES
            write_json(temporary / "pose_support" / "data.yaml", dict(path=str(output / "pose_support"),
                train="images/train", val="images/val", test="images/test", names=list(SUPPORT_CLASSES),
                kpt_shape=[18, 3], flip_idx=list(range(18))))
        engine_root = Path(rc_engine.__file__).resolve().parent
        marker = engine_root.parent.parent / "PUBLISHED_FROM"
        participant_revision = marker.read_text().strip() if marker.is_file() else None
        if participant_revision is not None and participant_revision != PACK_REVISION:
            raise ValueError(f"Unexpected organiser participant revision: {participant_revision}")
        engine_files = {str(p.relative_to(engine_root)): sha256(p.read_bytes()).hexdigest()
                        for p in sorted(engine_root.rglob("*.py"))}
        asset_files = {str(p.relative_to(engine_root)): sha256(p.read_bytes()).hexdigest()
                       for sub in ("assets/fixture", "assets/cell", "assets/fasteners", "assets/variation")
                       for p in sorted((engine_root / sub).rglob("*")) if p.is_file()}
        pack_root = Path(packdir).resolve()
        profiles = {str(p.relative_to(pack_root)): json.loads(p.read_text())
                    for p in sorted((pack_root / "profiles").glob("*.json"))}
        manifest = dict(schema=SCHEMA, task_hash=task_hash, seeds=seeds, profile=profile,
                        parents=len(records), images=len(records) * 6, split_override=split, heldout_rooms=list(heldout_rooms), room_override=room, camera_order=list(CAMERAS),
                        classes=list(CLASSES), keypoint_names=names, mujoco=mujoco.__version__,
                        label_writer_sha256=sha256(Path(__file__).read_bytes()).hexdigest(),
                        expected_participant_revision=PACK_REVISION, participant_revision=participant_revision, engine_source_hash=digest(engine_files),
                        engine_source_files=engine_files, engine_asset_hash=digest(asset_files),
                        profile_documents=profiles,
                        label_source="Exact MuJoCo geom segmentation and per-role MjData camera projection",
                        goal_source="Organiser _capture_episode_goal settled _goal_data; arm parked",
                        polygon_caveat="YOLO exterior polygons join visible islands, fill interior holes; raster masks exact",
                        visibility_convention="0 off-frame/behind,1 occluded,2 visible; rendered depth +3mm tolerance",
                        parent_split="heldout room=>val;explicit split overrides hash;sha256(canonical([task_hash,seed])) mod100:80/10/10;900000:900200 test; profiles share split",
                        elapsed_s=time.monotonic() - started)
        if support_labels:
            manifest["support_pose"] = dict(schema="physical-support-pose-v1", classes=list(SUPPORT_CLASSES),
                keypoint_names=[*names, *EXTRA_KEYPOINT_NAMES], kpt_shape=[18, 3],
                source_sha256=sha256((Path(__file__).parent / "support_labels.py").read_bytes()).hexdigest(),
                visibility="physical outward normal faces camera and >=2 solid annulus probes match host instance and depth within 3mm")
        manifest["files"] = {str(p.relative_to(temporary)): sha256(p.read_bytes()).hexdigest()
                             for p in sorted(temporary.rglob("*")) if p.is_file()}
        write_json(temporary / "manifest.json", manifest)
        (temporary / "manifest.sha256").write_text(sha256((temporary / "manifest.json").read_bytes()).hexdigest() + "\n")
        temporary.rename(output)
        temporary = None
        return manifest
    finally:
        if env is not None:
            env.close()
        if temporary is not None:
            shutil.rmtree(temporary)
        lock.rmdir()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", required=True)
    parser.add_argument("--seeds", required=True, help="start:stop or comma-separated seeds")
    parser.add_argument("--profile", choices=("public", "nominal", "eval"), default="public")
    parser.add_argument("--packdir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--split", choices=("train", "val", "test"))
    parser.add_argument("--room")
    parser.add_argument("--heldout-rooms", default="office")
    args = parser.parse_args()
    seeds = range(*map(int, args.seeds.split(":"))) if ":" in args.seeds else map(int, args.seeds.split(","))
    manifest = render_shard(args.task, seeds, args.profile, args.packdir, args.output, split=args.split, room=args.room, heldout_rooms=tuple(filter(None, args.heldout_rooms.split(","))))
    print(json.dumps({k: manifest[k] for k in ("schema", "parents", "images", "elapsed_s")}))


if __name__ == "__main__":
    main()
