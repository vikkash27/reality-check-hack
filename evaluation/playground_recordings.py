"""Read-only frame and label access for the local data-v1 recovery captures."""
from functools import lru_cache
import json
from pathlib import Path
import re

TRIAL = re.compile(r"bolt_to_tray_s[0-9]{1,10}_(?:clean|missed_grasp_retry|missed_grasp|delayed_close|blocked_grasp)")
CAMERAS = {"left", "right", "wrist"}
SUMMARY_FIELDS = ("parent_id", "task_id", "split", "variant", "seed", "instruction", "outcome", "reproduced",
                  "segment_counts", "imitation_rows")


class Recordings:
    def __init__(self, root):
        self.root = Path(root).absolute()

    def inside(self, *parts):
        path = self.root.joinpath(*parts)
        # Forbid symlinks within the recording store, including a linked store.
        if self.root.is_symlink() or path.resolve() != self.root.parent.resolve() / self.root.name / Path(*parts):
            raise ValueError("Unrecognised recording path.")
        return path

    def trial(self, key):
        if not TRIAL.fullmatch(key):
            raise ValueError("Unknown recording.")
        path = self.inside(key, "episode.json")
        if not path.is_file():
            raise ValueError("Recording is unavailable on this machine.")
        return path

    def summary(self, key):
        with self.trial(key).open() as stream:
            data = json.load(stream)
        if key != f"{data['task_id']}_s{data['seed']}_{data['variant']}":
            raise ValueError("Recording metadata and directory name differ.")
        return {"id": key, "assisted_retry_at": data.get("assisted_retry_at"), **{k: data[k] for k in SUMMARY_FIELDS}}

    def catalog(self):
        if not self.root.is_dir():
            return []
        return [self.summary(path.name) for path in sorted(self.root.iterdir())
                if TRIAL.fullmatch(path.name) and not path.is_symlink() and (path / "episode.json").is_file()]

    def labels(self, key):
        self.trial(key)
        path = self.inside(key, "steps.jsonl")
        return read_labels(path, path.stat().st_mtime_ns)

    def jpeg(self, key, camera, step):
        self.trial(key)
        if camera not in CAMERAS or not re.fullmatch(r"\d{1,4}", step, re.ASCII):
            raise ValueError("Unknown camera or step.")
        path = self.inside(key, "images", camera, f"{int(step):04}.jpg")
        if not path.is_file():
            raise ValueError("No recorded camera image at this step.")
        return path.read_bytes()


@lru_cache(maxsize=24)
def read_labels(path, modified):
    fields = ("step", "stage", "injected", "segment", "imitation_ok")
    with path.open() as stream:
        rows = [json.loads(line) for line in stream]
    if not rows or any(row["step"] != i for i, row in enumerate(rows)):
        raise ValueError("Recorded step sequence is incomplete.")
    return [{**{k: row[k] for k in fields}, "gripper": row["proprio"]["gripper"],
             "gripper_sent": row["sent_action"][6]} for row in rows]
