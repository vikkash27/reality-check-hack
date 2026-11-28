"""Build a synchronized Rerun review from participant JPEGs and executed-row traces."""

import argparse
import gzip
import hashlib
import json
from pathlib import Path

from evaluation.rerun_journal import CAMERAS, Episode, blueprint, log_episode


def record(reports, images, output):
    import rerun as rr
    import rerun.blueprint as rrb

    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        raise FileExistsError(output)
    rr.init("DEX-16 paired bolt pickup", spawn=False)
    rr.save(str(output))
    prefixes = []
    for report in reports:
        meta = json.loads(report.read_bytes())
        trace = json.loads(gzip.decompress(report.with_suffix(".json.gz").read_bytes()))
        ep = Episode(path=report, task_id="bolt_to_tray", seed=meta["case"]["seed"])
        ep.end = {
            "steps": meta["steps"],
            "policy_seconds": meta["policy_seconds"],
            "outcome": "success" if meta["success"] else "incomplete",
            "end_reason": meta["stop"] or ("done" if meta["success"] else "step_limit"),
        }
        folder = images / report.stem
        for role in CAMERAS:
            ep.goal[role] = (folder / f"goal-{role}.jpg").read_bytes()
            for group, data in (
                ("goal", ep.goal[role]),
                ("images", (folder / f"0-{role}.jpg").read_bytes()),
            ):
                if (
                    hashlib.sha256(data).hexdigest()
                    != meta["reset_camera_sha256"][group][role]
                ):
                    raise ValueError("Reset image differs from original trial")
        for c in trace["calls"]:
            frame = ep.frame(c["step"])
            frame.images = {
                r: (folder / f"{c['step']}-{r}.jpg").read_bytes() for r in CAMERAS
            }
            frame.act_ms = c["seconds"] * 1000
            frame.chunk_len = c["count"]
            frame.proprio = {"ee_pos": c["palm_xyz"], "gripper": c["measured_gripper"]}
        for step, action, *_ in trace["rows"]:
            ep.frame(step - 1).action = {"values": action[:6], "gripper": action[6]}
        for event, step in meta["events"].items():
            if step is not None:
                ep.frame(step).events.append(
                    ("WARN" if event == "stop" else "INFO", event)
                )
        prefix = f"arms/{meta['arm']}"
        prefixes.append(prefix)
        log_episode(rr, ep, prefix)
    rr.send_blueprint(blueprint(rrb, prefixes))
    rr.disconnect()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("images", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("reports", type=Path, nargs="+")
    record(**vars(p.parse_args()))
