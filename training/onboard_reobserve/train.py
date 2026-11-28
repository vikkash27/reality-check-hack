"""Read only the pinned sixteen permitted examples. Paths are used solely for joining pixels."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import cv2
import numpy as np

from .head import VIEWS, features, fit, predict, source_pixels

HERE = Path(__file__).resolve().parent
RECORDS = HERE.parents[1] / "evaluation/gemini_phase_planner/evidence/distill_train_decisions.jsonl"
RECORD_SHA = "7b3f387db2d100ce6d8b699294563a545625152c36664bddaa555c5fb7a41c35"
PARENTS = {"bolt_to_tray:984504", "bolt_to_tray:984506"}


def records():
    raw = RECORDS.read_bytes()
    if sha256(raw).hexdigest() != RECORD_SHA:
        raise ValueError("Unexpected training revision")
    rows = [json.loads(line) for line in raw.splitlines()]
    if len(rows) != 16 or {r["parent_id"] for r in rows} != PARENTS:
        raise ValueError("Unexpected training split")
    if not all(r["split"] == "distill_train" and r["allow_for_training"] is True
               and r["verified_for_distillation"] is True for r in rows):
        raise ValueError("Record is not permitted for training")
    return rows


def cached_records():
    path = HERE / "evidence/train_features.jsonl"
    return [json.loads(line) for line in path.read_text().splitlines()]


def write_frozen_fit(path):
    rows, source = cached_records(), records()
    if (len(rows) != len(source) or any(
        r["packet"] != s["student_input"]["packet_sha256"] or r["skill"] != s["teacher_action"]["skill"]
        for r, s in zip(rows, source)
    )):
        raise ValueError("Feature cache does not match permitted records")
    model = fit([r["features"] for r in rows], [r["skill"] for r in rows])
    raw = (json.dumps(model, separators=(",", ":")) + "\n").encode()
    # LAPACK varies slightly across platforms. The recorded hash pins the exact
    # macOS export; other systems must use an externally supplied exact snapshot.
    if sha256(raw).hexdigest() != MODEL_SHA:
        raise ValueError("Rebuilt weights differ from freeze; provide the exact model file")
    path.write_bytes(raw)


MODEL_SHA = "a985cfadea4c06499ee7db113b9d3828c04f65740305aab2b0ad7b5d6d1858b8"


def run(packets, output):
    x, labels, hashes, audit = [], [], [], []
    for row in records():
        directory = packets / f"{row['case_id']}_d{row['decision_index']}"
        public = row["student_input"]
        if json.loads((directory / "packet.json").read_text()) != public:
            raise ValueError("Image packet does not match the pinned public observation")
        def image(name):
            raw = (directory / (name + ".png")).read_bytes()
            rgb = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
            if rgb is None or rgb.shape != (360, 640, 3):
                raise ValueError(name)
            hashes.append(sha256(raw).hexdigest())
            return rgb
        sources = {v: source_pixels(image("start_" + v), image("goal_" + v)) for v in VIEWS[1:]}
        cur = {v: image("current_" + v) for v in VIEWS}
        p = public["proprio"]
        x.append(features(cur, sources, p["gripper"], p["ee_pos"][2]))
        labels.append(row["teacher_action"]["skill"])
        audit.append(dict(packet=public["packet_sha256"], features=x[-1].tolist(), skill=labels[-1]))
    if audit != cached_records():
        raise ValueError("Extracted training features differ from the freeze")
    model = fit(x, labels)
    output.write_text(json.dumps(model, separators=(",", ":")) + "\n")
    print("Train agreement", sum(predict(model, a) == b for a, b in zip(x, labels)), "/", len(x))
    print("Ordered PNG digests SHA256", sha256("".join(hashes).encode()).hexdigest())


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("packets", type=Path)
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    run(args.packets, args.output)
