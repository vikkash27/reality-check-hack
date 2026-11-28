"""Export a replay-verified simulator teacher episode with pre-action frame/label alignment."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import tempfile

from .seeds import check_seed


def export(source, destination):
    import numpy as np

    meta = json.loads((source / "episode.json").read_text())
    check_seed(meta["seed"])
    replay = meta.get("replay", {})
    outcome = meta["outcome"]
    if not (meta["accepted"] and outcome["success"] and replay["success"] and replay["hashes_match"]
            and replay["reproduced"] and replay["score"] == outcome["score"]):
        raise ValueError("Only completed, successful, exactly replayed demonstrations are eligible")
    task, seed = meta["task_id"], meta["seed"]
    parent = f"{task}:{seed}"
    split = "validation" if int(hashlib.sha256(parent.encode()).hexdigest()[:8], 16) % 5 == 0 else "train"
    rows = [json.loads(line) for line in (source / "steps.jsonl").read_text().splitlines()]
    count = outcome["steps"]
    if [r["step"] for r in rows] != list(range(1, count + 1)) or any(r["applied"] != 1 for r in rows):
        raise ValueError("Recording must contain one applied command per sequential control step")
    destination.mkdir(parents=True, exist_ok=True)
    output = destination / f"{task}_s{seed}_clean"
    if output.exists():
        raise FileExistsError(output)
    with tempfile.TemporaryDirectory(dir=destination) as temp:
        stage = Path(temp) / "episode"
        stage.mkdir()
        for name in ("images", "goal"):
            shutil.copytree(source / name, stage / name, copy_function=shutil.copyfile)
        with np.load(source / "arrays.npz", allow_pickle=False) as arrays, (stage / "steps.jsonl").open("w") as stream:
            delta = np.diff(arrays["commanded_target"], axis=0)
            if delta.shape != (count, 6) or not np.isfinite(delta).all() or np.max(np.abs(delta)) > 0.050001:
                raise ValueError("Invalid recorded joint target differences")
            for i, row in enumerate(rows):
                sent = row["action"]
                before = {k: arrays[k][i].tolist() for k in ("joint_pos", "joint_vel", "gripper", "ee_pos", "ee_quat")}
                command = [*sent["values"], sent["gripper"]]
                record = dict(step=i, stage=row["phase"], proprio=before, proposed_action=command, sent_action=command,
                              action=[*delta[i].tolist(), sent["gripper"]], injected=False, segment="clean",
                              imitation_ok=True, applied=1, state_hash=row["state_hash"], success=row["success"],
                              score=row["score"], doneness=row["doneness"], speed_scaled=row["speed_scaled"])
                stream.write(json.dumps(record, allow_nan=False) + "\n")
        result = dict(schema_version=1, parent_id=parent, split=split, seed=seed, task_id=task,
                      instruction=meta["instruction"], variant="clean", teacher=meta["teacher"],
                      generator_sha256=meta["teacher"]["source_sha256"], replay=replay, reproduced=True,
                      outcome=dict(outcome, step=count), imitation_rows=count, segment_counts={"clean": count},
                      stage_first_step={p["name"]:p["first_step"] for p in meta["phases"]},
                      source_episode_sha256=hashlib.sha256((source / "episode.json").read_bytes()).hexdigest())
        (stage / "episode.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
        os.rename(stage, output)
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("episode", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    print(export(args.episode, args.output))
