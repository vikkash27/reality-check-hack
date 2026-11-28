"""Freeze, capture and replay a flat-nut training panel with the DEX-11 teacher."""

import argparse
import json
import os
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

from data_pipeline.nut_teacher import capture, replay
from data_pipeline.nut_teacher.common import (
    BACKBONE,
    PACK,
    REPO,
    ROLES,
    SIZES,
    TEACHER,
    check_participant,
    dump,
    external,
    sha,
)
from data_pipeline.nut_teacher.panel import identities
from data_pipeline.sim import engine
from data_pipeline.sim.seeds import check_seed
from evaluation.challengers.nut_pose_scale.bench import Instrument

SEEDS = range(11963824, 11963832)


def read(path):
    return json.loads(path.read_text())


def freeze(root, shared, morphology=False):
    panel_path = root / "panel.json"
    if panel_path.exists():
        raise FileExistsError(panel_path)
    frozen = REPO / "data_pipeline/nut_teacher/evidence/panel.json"
    old = read(frozen)
    excluded = set(old["excluded_seed_ids"])
    hashes = set(old["excluded_reset_hashes"])
    sources = {}
    files = {frozen, shared / "nut-teacher/dex11-rgb-v1/windows/manifest.json"}
    for dirname in ("configs", "evaluation", "data_pipeline", "training"):
        files.update((REPO / dirname).rglob("*.json"))
    for parent in ("isaac-fasteners", "projectsim-paired-pilot-v1"):
        files.update((REPO / ".local" / parent).glob("*.json"))
    files.update((REPO / ".local/isaac-fasteners").glob("*pack*/manifest.json"))
    if morphology:
        files.add(root.parent / "windows/manifest.json")
        files.add(root.parent / "panel.json")
    for path in sorted(files):
        obj = read(path)
        seeds, resets = set(), set()
        identities(obj, seeds, resets)
        # The earlier DEX-11 source stores its exact reset under initial.physics.
        source = obj.get("source") if isinstance(obj, dict) else None
        if isinstance(source, dict) and isinstance(source.get("episodes"), dict):
            for previous in source["episodes"].values():
                initial = previous.get("initial", {})
                if "physics" in initial:
                    resets.add(initial["physics"])
        if seeds or resets:
            sources[str(path)] = {
                "seeds": len(seeds),
                "resets": len(resets),
                "sha256": sha(path),
            }
            excluded.update(seeds)
            hashes.update(resets)
    proposed = range(11963900, 11963908) if morphology else SEEDS
    if excluded.intersection(proposed):
        raise ValueError("Proposed seed in prior bank")
    scenes = external(root / "extern", "scenes")
    cases = []
    for seed in proposed:
        check_seed(seed)
        specs = {str(s): scenes.description(seed, s) for s in SIZES}
        for spec in specs.values():
            for part in spec["parts"]:
                part["spawn"]["pose"] = "lying"
        case = {
            "seed": seed,
            "split": "train",
            "room": scenes.room(seed),
            "specs": specs,
        }
        if morphology:
            asset = ("nut_shallow_chamfer", "nut_deep_chamfer")[seed % 2]
            for spec in specs.values():
                spec["parts"][0]["part"] = asset
            case.update(
                m24_asset=asset,
                asset_manifest_sha256=sha(
                    Path(os.environ["RC_NUT_ASSETS"]) / "assets.json"
                ),
            )
        cases.append(case)
    dump(
        panel_path,
        {
            "teacher": TEACHER,
            "participant": BACKBONE,
            "pack": PACK,
            "cases": cases,
            "excluded_seed_ids": sorted(excluded),
            "excluded_reset_hashes": sorted(hashes),
            "sources": sources,
            "split": "train",
        },
    )


def task(case, size):
    from rc_engine.tasks import tabletop as tt

    spec = case["specs"][str(size)]
    if "m24_asset" not in case:
        return tt.TableTask.from_pack(spec)
    from data_pipeline.projectsim_curriculum.panel import task_for

    assets = Path(os.environ["RC_NUT_ASSETS"])
    if sha(assets / "assets.json") != case["asset_manifest_sha256"]:
        raise ValueError("Project Sim assets changed")
    entries = read(assets / "assets.json")["assets"]
    entry = next(row for row in entries if row["id"] == case["m24_asset"])
    part = task_for(tt, entry, assets).part("nut").part
    return tt.TableTask.from_json(
        spec, default_visibility="public", kit={**tt.KIT, part.part_id: part}
    )


def new_env(eng, case, size, render):
    if "m24_asset" not in case:
        return capture.new_env(eng, case, size, render)
    env = eng.TabletopEnv(task(case, size))
    if not env.enforce_safety_stop:
        raise ValueError("Protective stops must be enforced")
    env.configure_episode("three_view", 1200, None)
    env.render = render
    raw = env.reset(case["seed"], options={"profile": "public", "room": case["room"]})
    if env._room_switch.shown != case["room"]:
        raise ValueError("Unexpected room")
    return env, raw


def collect_case(case, **settings):
    if "m24_asset" in case:
        with patch.object(capture, "new_env", new_env):
            capture.collect(case, **settings)
    else:
        capture.collect(case, **settings)


def collect(root, plan, workers):
    check_participant(root / "extern/participant")
    weights = Path(os.environ["RC_WEIGHTS_DIR"])
    settings = {
        "panel_sha256": sha(root / "panel.json"),
        "runtime": engine.provenance(engine.load()),
        "weights": {p.name: sha(p) for p in weights.iterdir() if p.is_file()},
    }
    if settings["runtime"]["bundle_published_from"] != PACK:
        raise ValueError("Unexpected pack")
    if (
        settings["weights"]["calibration.npz"]
        != "a52fd0e9b106abe1fd365b623806644de684725c87555915fe491c435ce78060"
    ):
        raise ValueError("Unexpected calibration")
    if (root / "capture.json").exists() and read(root / "capture.json") != settings:
        raise ValueError("Runtime changed")
    dump(root / "capture.json", settings)
    worker = partial(
        collect_case,
        extern=root / "extern",
        output=root,
        reserved=set(plan["excluded_reset_hashes"]),
    )
    with ProcessPoolExecutor(workers) as pool:
        list(pool.map(worker, plan["cases"]))


class PadTrace:
    """Passive probe at the native 20 Hz action boundary; force is normal force."""

    def __init__(self, eng, env, name):
        self.eng, self.env, self.name = eng, env, name
        self.instrument = Instrument(env)
        self.start, rotation = env.part_pose(name)
        self.start = self.start.copy()
        seat = env.seats["hex_" + name]
        part = env.task.part(name).part
        self.geometry = {
            "start_xyz_m": self.start.tolist(),
            "axis_z": float(rotation[2, 2]),
            "yaw_deg": float(np.degrees(np.arctan2(rotation[1, 0], rotation[0, 0]))),
            "seat_xy_m": list(seat.xy),
            "seat_yaw_deg": float(np.degrees(seat.flat_normal_yaw)),
            "across_flats_mm": 1000 * part.across_flats,
            "pocket_flats_mm": 1000 * seat.across_flats,
            "thickness_mm": 1000 * part.thickness,
            "mass_g": 1000 * env.model.body_mass[env.part_body[name]],
        }
        self.height, self.force = [], []
        self.pads = sorted(
            self.instrument.pad_ids, key=lambda i: env.model.geom(i).name
        )
        self.peaks = None

    def step(self, act):
        result = self.instrument.step(act)
        env = self.env
        normal = [0.0, 0.0]
        wrench = np.zeros(6)
        for index, contact in enumerate(env.data.contact[: env.data.ncon]):
            for tip, obj in (
                (contact.geom1, contact.geom2),
                (contact.geom2, contact.geom1),
            ):
                if tip in self.pads and env._geom_part.get(obj) == self.name:
                    self.eng.mujoco.mj_contactForce(env.model, env.data, index, wrench)
                    normal[self.pads.index(tip)] += max(0.0, float(wrench[0]))
        self.height.append(1000 * float(env.part_pose(self.name)[0][2] - self.start[2]))
        self.force.append(normal)
        self.peaks = dict(env.safety_peaks)
        return result

    def summary(self, folder, phases):
        force, height = np.array(self.force), np.array(self.height)
        held = force.min(axis=1) > 1e-4
        lift, transfer = (
            np.char.endswith(phases, "/" + phase) for phase in ("lift", "transfer")
        )
        retention = bool(
            lift.any()
            and transfer.any()
            and held[lift].all()
            and held[transfer].all()
            and height[transfer].min() >= 35.0
        )
        path = folder / "pad_trace.npz"
        np.savez_compressed(
            path, target_pad_normal_N=force, target_lift_mm=height, phase=phases
        )
        metrics = {
            "geometry": self.geometry,
            "source": path.name,
            "trace_sha256": sha(path),
            "pad_order": [self.env.model.geom(i).name for i in self.pads],
            "positive_normal_threshold_N": 1e-4,
            "bilateral_samples": int(held.sum()),
            "left_only_samples": int(
                ((force[:, 0] > 1e-4) & (force[:, 1] <= 1e-4)).sum()
            ),
            "right_only_samples": int(
                ((force[:, 1] > 1e-4) & (force[:, 0] <= 1e-4)).sum()
            ),
            "peak_pad_normal_N": force.max(axis=0).tolist(),
            "max_bilateral_lift_mm": float(max(0.0, height[held].max()))
            if held.any()
            else 0.0,
            "min_transfer_lift_mm": float(height[transfer].min())
            if transfer.any()
            else None,
            "clamps": dict(self.instrument.clamps),
            "safety_peaks": self.peaks,
            "all_lift_and_transfer_steps_retained": retention,
        }
        for name, active in (("lift", lift), ("transfer", transfer)):
            metrics[name + "_steps"] = int(active.sum())
            metrics[name + "_bilateral_steps"] = int((held & active).sum())
        return metrics


def replay_case(case, *, root, stage, reserved):
    eng = engine.load()
    raw_results = []
    for size in SIZES:
        folder = root / "episodes" / str(case["seed"]) / str(size)
        with np.load(folder / "trajectory.npz", allow_pickle=False) as journal:
            phases = journal["phase"]
        probes = []

        def instrumented(eng, case, size, render, probes=probes):
            env, raw = new_env(eng, case, size, render)
            probe = PadTrace(eng, env, "m" + str(size))
            probes.append(probe)
            env.step = probe.step
            return env, raw

        with (
            TemporaryDirectory(dir=root) as tmp,
            patch.object(replay, "new_env", instrumented),
        ):
            meta, windows = replay.replay_one(
                case, size, root, Path(tmp), eng, reserved
            )
            contact = probes[0].summary(folder, phases)
            meta["pad_measures"] = contact
            if meta["admitted"] and not contact["all_lift_and_transfer_steps_retained"]:
                meta.update(
                    admitted=False,
                    failure="incomplete bilateral lift or transfer",
                    windows=0,
                )
                windows = []
            if "m24_asset" in case:
                meta["m24_asset"] = case["m24_asset"]
                meta["asset_manifest_sha256"] = case["asset_manifest_sha256"]
                for row in windows:
                    row["object_id"] = case["m24_asset"] if size == 24 else "nut_m36"
                    row["m24_asset"] = case["m24_asset"]
            for row in windows:
                (Path(tmp) / row["file"]).rename(stage / row["file"])
            raw_results.append((meta, windows))
    replay.verify_pair(raw_results[0][0], raw_results[1][0])
    print("verified", case["seed"], [len(rows) for _, rows in raw_results], flush=True)
    return raw_results


def verify(root, plan, workers):
    os.environ["RC_SAFETY_STOP"] = "enforce"
    identity = read(root / "capture.json")
    if (
        engine.provenance(engine.load()) != identity["runtime"]
        or sha(root / "panel.json") != identity["panel_sha256"]
    ):
        raise ValueError("Capture/replay provenance changed")
    final = root / "windows"
    if final.exists():
        raise FileExistsError(final)
    with TemporaryDirectory(dir=root) as tmp:
        stage = Path(tmp) / "windows"
        stage.mkdir()
        worker = partial(
            replay_case,
            root=root,
            stage=stage,
            reserved=set(plan["excluded_reset_hashes"]),
        )
        episodes, windows, resets = {}, [], set()
        with ProcessPoolExecutor(workers) as pool:
            for pair in pool.map(worker, plan["cases"]):
                reset = pair[0][0]["initial"]["physics"]
                if reset in resets:
                    raise ValueError("Repeated reset between parents")
                resets.add(reset)
                for meta, rows in pair:
                    episodes[f"dex11-{meta['seed']}/m{meta['size']}"] = meta
                    windows.extend(rows)
        if len({r["sha256"] for r in windows}) != len(windows):
            raise ValueError("Duplicate action windows")
        source = dict(
            identity,
            teacher_commit=TEACHER,
            participant_commit=BACKBONE,
            teacher_mode="rgb",
            episodes=episodes,
            action_convention="applied target delta radians and absolute opening",
            camera_order=ROLES,
            hz=20,
            horizon=16,
        )
        dump(stage / "manifest.json", {"source": source, "windows": windows})
        stage.rename(final)
    rows = []
    for meta in episodes.values():
        rows.append(
            {
                "seed": meta["seed"],
                "size": meta["size"],
                "room": meta["room"],
                "reset": meta["initial"]["physics"],
                "m24_asset": meta.get("m24_asset", "nut_m24"),
                "score": meta["score"],
                "success": meta["success"],
                "admitted": meta["admitted"],
                "windows": meta["windows"],
                "failure": meta["failure"],
                "final_stage": meta["final_stage"],
                "selection": meta["selection"]["status"],
                "released": meta["released"],
                "hold": meta["hold"],
                "decoys_clear": meta["decoys_clear"],
                "stop": meta["stop"],
                "replayed_steps": meta["steps"],
                "trajectory_sha256": meta["trajectory_sha256"],
                "pad": meta["pad_measures"],
            }
        )
    by_size = {}
    for size in SIZES:
        subset = [r for r in rows if r["size"] == size]
        by_size["m" + str(size)] = {
            "attempts": len(subset),
            "placements": sum(r["success"] for r in subset),
            "admissions": sum(r["admitted"] for r in subset),
            "windows": sum(r["windows"] for r in subset),
            "retained_transfers": sum(
                r["pad"]["all_lift_and_transfer_steps_retained"] for r in subset
            ),
            "scores": [r["score"] for r in subset],
            "failures": dict(Counter(r["failure"] for r in subset if r["failure"])),
        }
    report = {
        "split": "train",
        "panel_sha256": identity["panel_sha256"],
        "manifest": "windows/manifest.json",
        "manifest_sha256": sha(final / "manifest.json"),
        "source": TEACHER,
        "participant": BACKBONE,
        "calibration": identity["weights"]["calibration.npz"],
        "pack": PACK,
        "runtime": {k: v for k, v in identity["runtime"].items() if k != "engine_dir"},
        "excluded_seed_count": len(plan["excluded_seed_ids"]),
        "excluded_reset_count": len(plan["excluded_reset_hashes"]),
        "seed_overlap": 0,
        "reset_overlap": 0,
        "bilateral_gate": "both target pad normals >0.0001 N at every 20 Hz lift and transfer sample, with every transfer sample >=35 mm above settled height",
        "by_size": by_size,
        "replayed_steps": sum(r["replayed_steps"] for r in rows),
        "rows": rows,
    }
    dump(root / "report.json", report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("freeze", "collect", "replay"))
    parser.add_argument("root", type=Path)
    parser.add_argument("--shared", type=Path)
    parser.add_argument("--morphology", action="store_true")
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    root = args.root.resolve()
    if args.mode == "freeze":
        freeze(root, args.shared, args.morphology)
    elif args.mode == "collect":
        collect(root, read(root / "panel.json"), args.workers)
    else:
        verify(root, read(root / "panel.json"), args.workers)


if __name__ == "__main__":
    main()
