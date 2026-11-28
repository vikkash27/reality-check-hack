"""Compact each completed arm and verify reset identity and physical comparison coverage."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

from .scenes import SIZES, SPLITS, digest


def write(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


def summarize(root, evidence):
    evidence.mkdir(parents=True, exist_ok=True)
    dataset = {}
    for split, seeds in SPLITS.items():
        path = root / "dataset" / (split + ".json")
        payload = json.loads(path.read_text())
        rs = payload["rows"]
        assert sorted((r["parent"], r["size"]) for r in rs) == [(s,n) for s in seeds for n in SIZES]
        dataset[split] = dict(manifest_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
            layouts=[{"parent": r["parent"], "room": r["room"], "state": r["state"],
                      "images": r["images"], "goal": r["goal"], "size": r["size"],
                      "visible_pixels": r["parts"][f"m{r['size']}"]["pixels"],
                      "flat": r["parts"][f"m{r['size']}"]["flat"]} for r in rs])
    record = json.loads((root / "gpu/launch.json").read_text())
    write(evidence / "dataset.json", dict(pack=payload["runtime"], archive_sha256=record["dataset_sha256"],
          volume=record["volume"], archive=f"runs/{record['run']}/dataset.tar", splits=dataset))
    selected = {}
    resets = {}
    for path in sorted(root.glob("*.jsonl")):
        rs = [json.loads(line) for line in path.read_text().splitlines()]
        if len(rs) != 2*len(SPLITS["test"]):
            raise ValueError(f"incomplete arm {path.name}")
        seen = set()
        case_rows = []
        for r in rs:
            key = r["seed"], r["size"]
            if key in seen:
                raise ValueError(f"duplicate case {key}")
            seen.add(key)
            reset = r["initial_state"], r["initial_images"]
            assert resets.setdefault(key, reset) == reset
            chosen = r["selected"]
            correct = bool(chosen and chosen[0]["nearest"] == f"m{r['size']}"
                           and chosen[0]["source_error_mm"] < 35)
            label = next(c for c in dataset["test"]["layouts"]
                         if c["parent"] == r["seed"] and c["size"] == r["size"])
            case_rows.append(dict(parent=r["seed"], size=r["size"], correct=correct,
                joint=bool(correct and (chosen[0]["pose"] == "lying") == label["flat"]),
                placed=r["success"], score=r["score"], initial_state=reset[0], wire_images=reset[1],
                chosen=chosen, action_sha256=r["action_hash"], stop=r["stop"], clamps=r["clamps"],
                clear=r["decoys_clear"], hold=r["hold_steps"], steps=r["steps"],
                lift_mm=r["max_contact_lift_mm"], act_s=r["in_process_act_s"], peaks=r["safety_peaks"]))
        assert seen == {(s,n) for s in SPLITS["test"] for n in SIZES}
        selected[path.stem] = case_rows
    write(evidence / "paired.json", selected)
    controls = {}
    for path in sorted(root.glob("*-*.json")):
        if path.name.split("-")[0] not in SPLITS:
            continue
        raw = json.loads(path.read_text())
        metrics = []
        for size in SIZES:
            for swap in ("none", "goal", "instruction", "both"):
                sub = [r for r in raw if r["size"] == size and r["swap"] == swap]
                metrics.append(dict(size=size, swap=swap, n=len(sub),
                    correct=sum(r["correct"] for r in sub), source_and_pose=sum(r["correct_posture"] for r in sub),
                    abstained=sum(not r["proposed"] for r in sub),
                    original_source=sum(r["source"] == f"m{size}" for r in sub),
                    other_source=sum(r["source"] == f"m{60-size}" for r in sub),
                    chance_expected_correct=sum(r["chance"] for r in sub),
                    state_correct=sum(r["state_correct"] for r in sub),
                    state_source_and_pose=sum(r["state_joint"] for r in sub)))
        controls[path.stem] = metrics
    write(evidence / "source.json", controls)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("root", type=Path)
    cli.add_argument("destination", type=Path)
    a = cli.parse_args()
    summarize(a.root, a.destination)
