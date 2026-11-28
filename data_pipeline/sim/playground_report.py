"""Audit a local paired VisionIK capture and write compact shareable evidence.

  python -m data_pipeline.sim.playground_report --data .local/playground/data-v1 --out evidence.json
"""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path

from .playground import CAMERAS, check_seed, parent


def audit(root):
    trials = []
    by_parent = defaultdict(dict)
    accepted = Counter()
    identifiers = {}
    for manifest in sorted(root.glob("*/episode.json")):
        episode = json.loads(manifest.read_text())
        path = manifest.parent
        check_seed(episode["seed"])
        group, split = parent(episode["seed"])
        if (group, split) != (episode["parent_id"], episode["split"]):
            raise ValueError(f"Incorrect parent/split: {path}")
        outcome = episode["outcome"]
        log = path / "steps.jsonl"
        rows = [json.loads(line) for line in log.read_text().splitlines()]
        if len(rows) != outcome["step"] or not episode["reproduced"]:
            raise ValueError(f"Unverified episode: {path}")
        digest = hashlib.sha256(log.read_bytes())
        for cam in CAMERAS:
            # Hash length-prefixed file contents in fixed order (goal then steps 0..T).
            for image in [path / "goal" / f"{cam}.jpg", *[
                    path / "images" / cam / f"{step:04d}.jpg" for step in range(len(rows) + 1)]]:
                jpeg = image.read_bytes()
                if not jpeg.startswith(b"\xff\xd8") or not jpeg.endswith(b"\xff\xd9"):
                    raise ValueError(f"Missing or invalid JPEG: {image}")
                digest.update(len(jpeg).to_bytes(8, "big"))
                digest.update(jpeg)
        variant = episode["variant"]
        if variant in by_parent[group]:
            raise ValueError(f"Duplicate variant: {path}")
        for i, row in enumerate(rows):
            if row["step"] != i or row["applied"] != 1 or len(row["action"]) != 7:
                raise ValueError(f"Incorrect transition alignment: {path}, {i}")
            if row["imitation_ok"]:
                if not outcome["success"] or row["injected"] or row["segment"] not in {"clean", "recovery"}:
                    raise ValueError(f"Invalid imitation label: {path}, {i}")
                accepted[(split, row["segment"])] += 1
        if sum(r["imitation_ok"] for r in rows) != episode["imitation_rows"]:
            raise ValueError(f"Incorrect imitation count: {path}")
        by_parent[group][variant] = ([r["state_hash"] for r in rows], episode.get("assisted_retry_at"))
        trials.append({"directory": path.name, "seed": episode["seed"], "split": split, "variant": variant,
                       "success": outcome["success"], "score": outcome["score"], "steps": len(rows),
                       "quality": outcome["quality"], "injected_steps": sum(r["injected"] for r in rows),
                       "imitation_rows": episode["imitation_rows"], "assisted_retry_at": episode.get("assisted_retry_at"),
                       "replayed_all_state_hashes": episode["replay"]["hashes_match"],
                       "policy_calls": episode["policy_calls"], "native_policy_seconds": episode["policy_s"],
                       "journal_plus_jpegs_sha256": digest.hexdigest()})
        identifiers.update({k: episode[k] for k in ("engine", "opencv", "release_code", "release_model")})
    if not trials:
        raise ValueError("No completed episodes")
    paired = []
    for group, variants in sorted(by_parent.items()):
        if not {"missed_grasp", "missed_grasp_retry"}.issubset(variants):
            continue
        control, _ = variants["missed_grasp"]
        assisted, trigger = variants["missed_grasp_retry"]
        if trigger is None:
            continue
        if trigger > min(len(control), len(assisted)) or control[:trigger] != assisted[:trigger]:
            raise ValueError(f"State histories differ before the assisted retry: {group}")
        paired.append({"parent_id": group, "identical_physics_transitions_before_retry": trigger})
    return {"schema_version": 1, "data_path": ".local/playground/data-v1", **identifiers,
            "scope": "Native macOS MuJoCo public practice. Diagnostic 420-step cap; local engine scores. "
                     "Even bolt-to-tray development seeds. Clean-success scouting selected extra parents with "
                     "trainable targets; results are not a representative success-rate estimate.",
            "protocol": {"clean": "Unmodified released policy.",
                         "delayed_close": "Force gripper open for the first 12 close-stage steps, then resume.",
                         "missed_grasp": "Force gripper open through first close and first 12 lift steps, then resume.",
                         "blocked_grasp": "Force gripper open throughout all close and lift stages.",
                         "missed_grasp_retry": "Same disturbance as missed_grasp. If the observed gripper is below "
                           "0.10 at transfer, invoke Kazy's retry stage once with its existing camera target and "
                           "command tracker. This demonstration teacher knows a disturbance was injected."},
            "labels": "Each pre-action observation has wrist/left/right JPEGs, goal views and full wire proprio. "
                      "Target is actual change to the simulator commanded target plus absolute sent gripper. "
                      "Only terminal successes reproduced by full command replay may supply targets; injected steps, "
                      "perturbed prefixes, abandoned attempts and all failed-episode actions are excluded.",
            "split": "sha256('bolt_to_tray:<seed>') first eight hex digits as integer modulo 5; 0 validation, else train",
            "trials": trials, "matched_retry_comparisons": paired,
            "accepted_transitions": {f"{s}_{k}": v for (s, k), v in sorted(accepted.items())}}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.write_text(json.dumps(audit(args.data), indent=2) + "\n")
