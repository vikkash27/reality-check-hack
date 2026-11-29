"""Execute a pinned student prefix and collect a physically verified expert correction."""

import argparse
import os
import subprocess
import sys
from collections import Counter
from contextlib import closing
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from data_pipeline.expanded_native.collect import (
    PACK,
    Witness,
    json_digest,
    measured,
    replay,
    verify_loader,
    wire_step,
)
from data_pipeline.expanded_native.ordered import TangentBoreTeacher
from data_pipeline.native_nut_engagement.primitives import ClearPocketTeacher
from data_pipeline.public_curriculum import collect as stock
from data_pipeline.sim import engine
from data_pipeline.sim.seeds import check_seed
from data_pipeline.sim.teacher import BoltToTrayTeacher, Phase
from training.playground_fit_data import sha256

TRAIN = range(21861200, 21861204)
WEIGHTS = "31eff268855dec4722942cead9d76d6c57372b11b9ba2cfc2dbdb22781cf4b49"
MODEL_FILES = {
    "model.py": "639560b9d642771848c41385d3e6aecc2ce49b6721d8bcb753bdfe98ba9e52aa",
    "spatial/model.py": "2ecdc3ae497ac0730b2e4dc183b2102885a61eb8213695ea6033304733056899",
    "spatial/participant.py": "3c6df2f522e3a32ae5c6a3fdee25ea13efd08864389110845580edbfff9f9eee",
}
ROOT = Path(__file__).resolve().parents[2]
PREFIX_LIMIT = 360


def load_student(eng, weights, model_root):
    import torch

    package = model_root / "training/pure_vla"
    if sha256(weights) != WEIGHTS or any(
        sha256(package / name) != digest for name, digest in MODEL_FILES.items()
    ):
        raise ValueError("Student checkpoint or inference code identity mismatch")
    sys.path[:0] = [str(package.parent), str(eng.dir.parent / "starter/rc_sdk")]
    from pure_vla.spatial.model import load_policy
    from pure_vla.spatial.participant import decode_images

    torch.set_num_threads(1)
    policy = load_policy(weights, "cpu")

    def predict(packet):
        state = [*packet["proprio"]["joint_pos"], packet["proprio"]["gripper"]]
        rows = np.asarray(
            policy.act(decode_images(packet), packet["instruction"], state),
            dtype=np.float32,
        )
        if (
            rows.shape != (6, 7)
            or not np.isfinite(rows).all()
            or np.max(np.abs(rows[:, :6])) > 0.050001
            or np.min(rows[:, 6]) < 0
            or np.max(rows[:, 6]) > 1
        ):
            raise ValueError("Unexpected checkpoint action")
        return rows

    return predict, torch.__version__


def recipe(seed):
    if seed not in TRAIN:
        raise ValueError("Outside the four correction-only training leases")
    check_seed(seed)
    i = seed - TRAIN.start
    size = (24, 24, 30, 30)[i]
    target = ("bolt", "nut")[i % 2]
    other = "nut" if target == "bolt" else "bolt"
    spot = ([0.61, -0.25], [0.79, -0.21], [0.73, -0.29], [0.52, -0.25])[i]
    decoy = ([0.84, -0.11], [0.51, -0.26], [0.52, -0.21], [0.79, -0.17])[i]
    assets = {
        "bolt": f"bolt_m{size}x{70 if size == 24 else 100}",
        "nut": f"nut_m{size}",
    }
    parts = [
        {
            "id": name,
            "part": assets[name],
            "spawn": {
                "xy": xy,
                "jitter": [0.011, 0.013],
                "yaw_jitter_deg": 45,
                "pose": "lying",
            },
        }
        for name, xy in ((target, spot), (other, decoy))
    ]
    seat = ("bore_m" if target == "bolt" else "hex_m") + str(size)
    dest = "round bore" if target == "bolt" else "hex pocket"
    instruction = f"Place the M{size} {target} in its matching {dest}. Leave the {other} where it is."
    spec = {
        "task_id": "correct_matching_fastener",
        "visibility": "public",
        "instruction": instruction,
        "parts": parts,
        "goals": [{"part": target, "seat": seat}],
        "decoys": [{"part": other, "not_in": [seat]}],
    }
    return spec, target, other, ("workshop", "office", "industrial_bay", "real_cell")[i]


def make_env(eng, spec):
    from rc_engine.tasks.tabletop import TableTask

    env = eng.TabletopEnv(TableTask.from_json(spec))
    env.configure_episode("three_view", 1200, None)
    if not env.enforce_safety_stop:
        env.close()
        raise ValueError("Native safety enforcement is required")
    return env


class ClearApproach(BoltToTrayTeacher):
    def _plan(self):
        palm, rot = self.site_pose(self.q_target)
        return [
            Phase("takeover_clear", 1.0, palm + [0, 0, 0.06], rot, 0.004, 12),
            Phase("cleared", 1.0, wait=10**9),
        ]


def geometry(env, target):
    pads = [
        env.data.geom_xpos[env.model.geom("gripper/" + side + "_pad1").id]
        for side in ("left", "right")
    ]
    centre = np.mean(pads, axis=0)
    xyz, rotation = env.part_pose(target)
    if target == "nut":
        grasp = xyz.copy()
    else:
        points = env.bolt_points(target)
        grasp = points["under_head"] + 0.29 * (points["tip"] - points["under_head"])
    return centre, grasp, xyz, rotation


def run_one(eng, spec, target, other, seed, room, predict, folder):
    with closing(make_env(eng, spec)) as env:
        env.render = True
        raw = env.reset(seed, {"profile": "public", "room": room})
        initial_hash = env.state_hash()
        initial = {p: env.part_pose(p)[0] for p in env.part_body}
        initial_pads = geometry(env, target)[0]
        witness = Witness(env)
        samples = 0
        native_measure = env._safety.measure

        def measure(data):
            nonlocal samples
            samples += 1
            return native_measure(data)

        env._safety.measure = measure
        journal = {
            k: []
            for k in (
                "requested",
                "action",
                "state",
                "state_hash",
                "phase",
                "commanded_target_before",
                "commanded_target_after",
                "joint_vel",
                "palm_xyz",
                "palm_quat",
                "measured_part_xyz",
                "measured_part_rotation",
                "geometric_grasp_xyz",
                "pad_centre_xyz",
                "bilateral",
                "source",
            )
        }
        calls = []
        chunk = []
        handoff = None
        teacher = None
        clearing = False
        result = None
        rejection = None
        lift = 0.0
        held = 0
        gap = 0
        max_gap = 0
        release = None
        drift = 0.0
        while env.step_count < 1200:
            step = env.step_count
            centre, grasp, xyz, rotation = geometry(env, target)
            lateral = float(np.linalg.norm((centre - grasp)[:2]))
            relative_z = float(centre[2] - grasp[2])
            descended = float(initial_pads[2] - centre[2])
            if handoff is None:
                if env._contact_parts():
                    rejection = "student_contact_before_cutoff"
                    break
                # A mere offset at home is insufficient. Require a sustained
                # descent towards the part plane while the jaws miss laterally.
                if (
                    step >= 12
                    and descended >= 0.055
                    and relative_z < 0.155
                    and lateral >= 0.040
                ):
                    handoff = {
                        "step": step,
                        "state_hash": env.state_hash(),
                        "miss_xy_m": lateral,
                        "height_above_grasp_m": relative_z,
                        "descent_m": descended,
                        "phase": "descending_lateral_miss",
                        "grasp_xyz_m": grasp.tolist(),
                        "pad_centre_xyz_m": centre.tolist(),
                    }
                    stock.write(folder / "handoff-snapshot.json", env.replay_snapshot())
                    teacher = ClearApproach(env, eng.mujoco)
                    clearing = True
                elif step >= PREFIX_LIMIT:
                    rejection = "no_observed_off_target_approach_within_prefix"
                    break
            if handoff is None:
                if not chunk:
                    env.render = True
                    raw = env._obs()
                    packet = eng.schema.encode_obs(env.spec, step, raw, 90)
                    rows = predict(packet)
                    calls.append(
                        {
                            "frame": step,
                            "packet_sha256": json_digest(packet),
                            "requested": rows.tolist(),
                        }
                    )
                    chunk = list(rows)
                row = chunk.pop(0)
                phase = "student"
            else:
                delta, grip, phase = teacher.act(step)
                if clearing and phase == "cleared":
                    factory = (
                        TangentBoreTeacher if target == "bolt" else ClearPocketTeacher
                    )
                    teacher = factory(env, eng.mujoco)
                    clearing = False
                    delta, grip, phase = teacher.act(step)
                row = np.r_[delta, grip]
                if phase == "release" and release is None:
                    release = {
                        "step": step,
                        "bilateral_before_open": len(
                            witness.observe(env).get(target, ())
                        )
                        == 2,
                        "explicit_open": bool(grip == 1.0),
                    }
                    if target == "bolt":
                        seat = env.seats[env.task.goals[0].seat]
                        release["bolt_tip_height_above_fixture_m"] = float(
                            env.bolt_points(target)["tip"][2] - seat.top_z
                        )
            env.render = False
            before = {
                "state": measured(raw),
                "joint_vel": np.asarray(raw.joint_vel),
                "palm_xyz": np.asarray(raw.ee_pos),
                "palm_quat": np.asarray(raw.ee_quat),
                "commanded_target_before": env.target.copy(),
                "measured_part_xyz": xyz,
                "measured_part_rotation": rotation,
                "geometric_grasp_xyz": grasp,
                "pad_centre_xyz": centre,
            }
            result, applied = wire_step(eng, env, row)
            if teacher is not None:
                teacher.observe(env.target)
            raw = result.obs
            bilateral = len(witness.observe(env).get(target, ())) == 2
            after = {
                "phase": phase,
                "requested": row,
                "action": applied,
                "state_hash": env.state_hash(),
                "bilateral": bilateral,
                "source": "student" if handoff is None else "expert",
                "commanded_target_after": env.target.copy(),
            }
            for k, v in (before | after).items():
                journal[k].append(v)
            drift = max(
                drift, float(np.linalg.norm(env.part_pose(other)[0] - initial[other]))
            )
            if phase == "test_lift" and bilateral:
                lift = max(
                    lift, float(env.part_pose(target)[0][2] - initial[target][2])
                )
            if lift >= 0.025 and release is None:
                held += 1
                gap = 0 if bilateral else gap + 1
                max_gap = max(max_gap, gap)
            if env.protective_stop:
                rejection = "native_protective_stop"
            elif witness.exceeded():
                rejection = "substep_safety_limit"
            elif drift > 0.004:
                rejection = "distractor_moved_more_than_4mm"
            elif max_gap > 2:
                rejection = "expert_grasp_lost"
            elif phase == "hold" and teacher.state.phase_step >= 32:
                rejection = "expert_placement_unsettled"
            if rejection or result.done:
                break
        goals = [asdict(g) for g in env.last_eval.goals] if env.last_eval else []
        if rejection is None and not (
            handoff
            and result
            and result.success
            and env.hold >= eng.HOLD_STEPS
            and lift >= 0.025
            and held
            and release
            and release["bilateral_before_open"]
            and release["explicit_open"]
            and release.get("bolt_tip_height_above_fixture_m", -1) < 0
            and all(g["released"] and g["at_rest"] and g["met"] for g in goals)
            and samples == 10 * env.step_count
        ):
            rejection = "missing_expert_finish_or_witness"
        meta = {
            "seed": seed,
            "room": room,
            "accepted": rejection is None,
            "rejection": rejection,
            "steps": env.step_count,
            "initial_hash": initial_hash,
            "retry_start": handoff["step"] if handoff else None,
            "native_done": bool(result and result.done),
            "native_success": bool(result and result.success),
            "score": float(result.score) if result else 0.0,
            "goals": goals,
            "hold_steps": env.hold,
            "protective_stop": env.protective_stop,
            "substep_peaks": witness.peaks(),
            "safety_sample_count": samples,
            "handoff": handoff,
            "native_bilateral_test_lift_m": lift,
            "expert_transport_steps": held,
            "longest_missing_contact": max_gap,
            "release": release,
            "max_decoy_drift_m": drift,
            "policy_call_count": len(calls),
            "stage_counts": dict(Counter(journal["phase"])),
        }
        stock.write(folder / "student-calls.json", calls)
        return meta, {
            k: np.asarray(
                v, dtype=np.float64 if k in ("requested", "action", "state") else None
            )
            for k, v in journal.items()
        }


def run(args):
    if args.out.exists():
        raise FileExistsError(args.out)
    eng = engine.load()
    runtime = engine.provenance(eng)
    if (
        runtime["bundle_published_from"] != PACK
        or os.environ.get("RC_SAFETY_STOP") != "enforce"
    ):
        raise ValueError("Require pinned pack and native safety")
    predict, torch_version = load_student(eng, args.weights, args.model_root)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.out.parent) as temp:
        out = Path(temp) / "run"
        out.mkdir()
        (out / "episodes").mkdir()
        episodes = []
        windows = []
        source = {
            "code_revision": subprocess.check_output(
                ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
            ).strip(),
            "runtime": runtime,
            "student_weights_sha256": WEIGHTS,
            "student_model_sources": MODEL_FILES,
            "torch": torch_version,
            "student_receding_horizon": 6,
            "privileged_labels": "world-frame target/grasp geometry recorded before each action; kept outside policy input",
            "collector_sha256": sha256(Path(__file__)),
            "expert_sources": {
                str(p.relative_to(ROOT)): sha256(p)
                for p in [
                    ROOT / "data_pipeline/expanded_native" / (n + ".py")
                    for n in ("collect", "ordered", "mixed", "assembly")
                ]
                + [
                    ROOT / "data_pipeline/native_nut_engagement/primitives.py",
                    ROOT / "data_pipeline/sim/teacher.py",
                    ROOT / "data_pipeline/sim/nut_teacher.py",
                    ROOT / "data_pipeline/sim/fixture_bolt_teacher.py",
                ]
            },
        }
        for seed in TRAIN:
            spec, target, other, room = recipe(seed)
            parent = f"student-correction-{seed}"
            folder = out / "episodes" / parent
            folder.mkdir()
            meta, journal = run_one(
                eng, spec, target, other, seed, room, predict, folder
            )
            path = folder / "trajectory.npz"
            np.savez_compressed(path, **journal)
            with closing(make_env(eng, spec)) as env:
                calls, fingerprint = replay(eng, env, seed, room, meta, journal, folder)
            case = {
                "parent": parent,
                "scene_group": parent,
                "seed": seed,
                "variant": "student_takeover",
                "split": "train",
                "catalog_split": "development",
                "task": target + "_correction",
                "target": target,
                "object_id": spec["parts"][0]["part"],
            }
            rows = []
            if calls:
                rows = stock.windows(
                    case,
                    folder,
                    dict(meta, instruction=spec["instruction"], calls=calls),
                    journal,
                )
                for row in rows:
                    t = row["frame"]
                    if (
                        not np.all(journal["source"][t : t + 16] == "expert")
                        or t < meta["retry_start"]
                    ):
                        raise ValueError("Student action entered imitation output")
                    original = folder / row["file"]
                    row["file"] = f"{parent}-{t:04}.npz"
                    original.rename(out / row["file"])
                    row["panel"] = "fresh_student_correction"
            episode = {
                **meta,
                **case,
                "task_spec": spec,
                "replayed": True,
                "physical": {"accepted": meta["accepted"]},
                "reset_views": fingerprint,
                "trajectory_sha256": sha256(path),
                "windows": len(rows),
            }
            stock.write(folder / "episode.json", episode)
            episodes.append(episode)
            windows.extend(rows)
            print(
                seed,
                target,
                meta["accepted"],
                meta["rejection"],
                meta["handoff"],
                meta["substep_peaks"],
                len(rows),
                flush=True,
            )
        source["episodes"] = {
            e["parent"]: {
                k: e[k]
                for k in ("replayed", "physical", "split", "scene_group", "object_id")
            }
            for e in episodes
            if e["accepted"]
        }
        stock.write(out / "manifest.json", {"source": source, "windows": windows})
        loader = verify_loader(out, windows, args.validation)
        stock.write(
            out / "report.json",
            {
                "manifest_sha256": sha256(out / "manifest.json"),
                "attempts": episodes,
                "loader": loader,
                "admitted": sum(e["accepted"] for e in episodes),
                "windows": len(windows),
                "seed_reservation": list(TRAIN),
            },
        )
        out.rename(args.out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--model-root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--validation", type=Path)
    run(parser.parse_args())
