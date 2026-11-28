"""Run one immutable participant against the predeclared local CPU panel."""
import argparse
from collections import Counter
import hashlib
import importlib
import json
import os
from pathlib import Path
import sys

import cv2
import numpy as np

from data_pipeline.sim import engine
from evaluation.challengers.fastener_goals.benchmark import encoded_digest, episode

PACK = "60b22acaa2deda6b93b18d8af04e178f62a7c561"
ROOMS = ("office", "workshop", "industrial_bay", "real_cell")
SEATS = ["tray", "hex_m24", "hex_m30", "hex_m36", "bore_m16", "bore_m24", "bore_m30"]
PUBLIC = "bolt_and_nut_to_fixture"
# Six flat and two on-edge starts per size, with both variants on each layout.
PANEL = [(905610 + i, size) for i in range(8) for size in ("m24", "m36")]
PANEL += [(905618, PUBLIC), (905619, PUBLIC)]


def digest(root):
    files = {p.relative_to(root).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
             for p in sorted(root.rglob("*")) if p.is_file() and
             not set(p.relative_to(root).parts) & {".git", "__pycache__"}}
    return encoded_digest(files)


def environment(eng, seed, variant):
    if variant == PUBLIC:
        return engine.task_env(eng, PUBLIC)
    from rc_engine.tasks.tabletop import TableTask

    i = seed - 905610
    parts = []
    for name, xy, edge in (("m24", [.82, -.10], i in (6, 7)),
                           ("m36", [.74, -.27], i in (0, 4))):
        parts.append(dict(id=name, part="nut_" + name, spawn=dict(
            xy=xy, jitter=[.016, .018], yaw_jitter_deg=28, pose="on_edge" if edge else "lying")))
    parts.append(dict(id="decoy", part=("nut_m12", "washer_m16")[i % 2], spawn=dict(
        xy=[.58, -.30], jitter=[.012, .012], yaw_jitter_deg=28, pose="lying")))
    spec = dict(task_id="lab_size_paired", kind="tabletop", visibility="public",
                instructions=[f"Seat the {variant.upper()} nut in its matching hex pocket."],
                parts=parts, spawn_swap=True, goals=[dict(part=variant, seat="hex_" + variant)],
                decoys=[dict(part=p["id"], not_in=SEATS) for p in parts if p["id"] != variant])
    return eng.TabletopEnv(TableTask.from_pack(spec))


class Instrument:
    """Observe the evaluator's step boundary. The participant receives only the wire packet."""

    def __init__(self, env):
        self.env = env
        self.original_step = env.step
        self.clamps = Counter()
        self.pinch_steps = Counter()
        self.lift_mm = {}
        self.joint_max = self.grip_max = 0.
        self.grip_min = 1.
        self.pad_ids = {i for i in range(env.model.ngeom)
                        if (env.model.geom(i).name or "").endswith(("left_pad1", "right_pad1"))}
        if len(self.pad_ids) != 2:
            raise ValueError(f"expected two pads, found {self.pad_ids}")

    def step(self, action):
        env = self.env
        if env.step_count == 0:
            self.initial_z = {p: env.part_pose(p)[0][2] for p in env.part_body}
        values = np.asarray(action.values)
        assert values.shape == (6,) and np.isfinite(values).all() and np.isfinite(action.gripper)
        self.joint_max = max(self.joint_max, float(abs(values).max()))
        self.grip_min = min(self.grip_min, action.gripper)
        self.grip_max = max(self.grip_max, action.gripper)
        self.clamps["joint_target"] += int(np.any(
            (env.target + values < env.ctrl_range[:6, 0] - 1e-9)
            | (env.target + values > env.ctrl_range[:6, 1] + 1e-9)))
        result = self.original_step(action)
        self.clamps.update(result.limits["speed_scaled"])
        contacts = {}
        for c in env.data.contact[:env.data.ncon]:
            for pad, obj in ((int(c.geom1), int(c.geom2)), (int(c.geom2), int(c.geom1))):
                if pad in self.pad_ids and obj in env._geom_part:
                    contacts.setdefault(env._geom_part[obj], set()).add(pad)
        for part, pads in contacts.items():
            if len(pads) == 2:
                self.pinch_steps[part] += 1
                lift = 1000 * (env.part_pose(part)[0][2] - self.initial_z[part])
                self.lift_mm[part] = round(max(self.lift_mm.get(part, 0.), lift), 2)
        return result


def run(args):
    cv2.setNumThreads(1)
    os.environ["RC_SAFETY_STOP"] = args.safety
    eng = engine.load()
    provenance = engine.provenance(eng)
    assert provenance["bundle_published_from"] == PACK
    source = args.source.resolve()
    sys.path.insert(0, str(source))
    module, name = json.loads((source / "manifest.json").read_text())["entry_point"].split(":")
    constructor = getattr(importlib.import_module(module), name)
    report = dict(source=digest(source), weights=digest(Path(os.environ["RC_WEIGHTS_DIR"])),
                  runtime=provenance, opencv=cv2.__version__, safety=args.safety, rows=[])
    for seed, variant in PANEL:
        room = ROOMS[(seed - 905610) % 4]
        env = environment(eng, seed, variant)
        try:
            policy = constructor()
            policy.load()
            meter = Instrument(env)
            env.step = meter.step
            initial = {}
            act = policy.act

            def record(packet):
                if packet["step"] == 0:
                    for field in ("images", "goal", "proprio"):
                        initial[field] = encoded_digest(packet[field])
                return act(packet)
            policy.act = record
            row = episode(eng, env, policy, room, seed, "anonymous")
            row.update(variant=variant, initial=initial, pinch_steps=meter.pinch_steps,
                       pinch_lift_mm=meter.lift_mm, clamps=meter.clamps,
                       joint_max_rad=meter.joint_max, grip_range=[meter.grip_min, meter.grip_max],
                       stop=env.protective_stop, safety_peaks=env.safety_peaks,
                       decoys_clear=env.last_eval.decoys_clear, hold_steps=env.hold)
            report["rows"].append(row)
            print(seed, variant, row["success"], row["score"], row["stop"], flush=True)
        finally:
            env.close()
        tmp = args.output.with_suffix(".partial")
        tmp.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    tmp.rename(args.output)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("source", type=Path)
    cli.add_argument("output", type=Path)
    cli.add_argument("--safety", choices=("measure", "enforce"), default="measure")
    args = cli.parse_args()
    if args.output.exists() or args.output.with_suffix(".partial").exists():
        cli.error("choose a fresh output")
    run(args)
