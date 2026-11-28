"""Current-pack terminal rollouts. Run each source in a separate Python process."""
import argparse
import hashlib
import importlib
import json
import os
from pathlib import Path
import sys

import cv2
from data_pipeline.sim import engine
from evaluation.challengers.fastener_goals.benchmark import episode

PACK_REV = "60b22acaa2deda6b93b18d8af04e178f62a7c561"
# Paired counterfactuals have identical parts, start poses and room, but different goals.
PANELS = {
    "authored": [
        ("m24", 918160, "office", "Seat the M24 nut in its matching hex pocket."),
        ("m36", 918160, "office", "Seat the M36 nut in its matching hex pocket."),
        ("m24", 918161, "real_cell", "Place the smaller nut in its matching pocket."),
        ("m36", 918161, "real_cell", "Place the larger nut in its matching pocket."),
        ("lab_ordered_fixture", 918162, "workshop", None),
        ("lab_ordered_fixture", 918163, "office", None),
    ],
    "diagnostic": [("lab_ordered_fixture", 746700, "office", None)],
    "public": [
        ("bolt_to_tray", 918164, "office", None),
        ("bolt_to_tray", 918165, "real_cell", None),
        ("bolt_and_nut_to_fixture", 918166, "workshop", None),
        ("bolt_and_nut_to_fixture", 918167, "office", None),
    ],
}


def environment(eng, task, instruction):
    if instruction is None:
        return engine.task_env(eng, task)
    from rc_engine.tasks.tabletop import TableTask
    parts = [
        {"id": name, "part": "nut_" + name,
         "spawn": {"xy": xy, "jitter": [.016, .018], "yaw_jitter_deg": 28, "pose": "lying"}}
        for name, xy in (("m24", [.82, -.10]), ("m36", [.74, -.27]))
    ]
    other = "m24" if task == "m36" else "m36"
    spec = dict(task_id="lab_kit_choice", kind="tabletop", visibility="public",
                instructions=[instruction], parts=parts, spawn_swap=True,
                goals=[dict(part=task, seat="hex_" + task)],
                decoys=[dict(part=other, not_in=["hex_m24", "hex_m30", "hex_m36"])])
    return eng.TabletopEnv(TableTask.from_pack(spec))


def digest(root):
    files = {p.relative_to(root).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
             for p in sorted(root.rglob("*")) if p.is_file() and
             not set(p.relative_to(root).parts) & {".git", "__pycache__"}}
    return hashlib.sha256(json.dumps(files, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("source", type=Path)
    cli.add_argument("panel", choices=PANELS)
    cli.add_argument("out", type=Path)
    args = cli.parse_args()
    if args.out.exists():
        cli.error("choose a new output path")
    os.environ["RC_SAFETY_STOP"] = "measure"  # Mandatory arm limits remain enforced.
    cv2.setNumThreads(1)
    eng = engine.load()
    revision = (eng.dir.parent / "PUBLISHED_FROM").read_text().strip()
    if revision != PACK_REV:
        raise ValueError("wrong public pack revision")
    source = args.source.resolve()
    sys.path.insert(0, str(source))
    entry = json.loads((source / "manifest.json").read_text())["entry_point"]
    module, name = entry.split(":")
    policy_class = getattr(importlib.import_module(module), name)
    report = dict(pack=revision, source_sha256=digest(source), entry=entry,
                  weights_sha256=digest(Path(os.environ["RC_WEIGHTS_DIR"])),
                  mujoco=eng.mujoco.__version__, opencv=cv2.__version__, rows=[])
    for task, seed, room, instruction in PANELS[args.panel]:
        env = environment(eng, task, instruction)
        try:
            policy = policy_class()
            policy.load()
            row = episode(eng, env, policy, room, seed, "anonymous")
            row.update(task=task, stop=env.protective_stop, safety_peaks=env.safety_peaks)
            print(task, seed, row["score"], row["reason"], row["stop"], flush=True)
            report["rows"].append(row)
        finally:
            env.close()
    args.out.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
