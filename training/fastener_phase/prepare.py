"""Freeze issued commands and replay evidence for two training and three validation parents."""

import argparse
import base64
import gzip
import json
from pathlib import Path

import numpy as np

from training.playground_fit_data import sha256

TRAIN = (10004, 10006)
VALID = (10038, 861214, 861222)


def prepare(old, fresh, output):
    output.mkdir(parents=True, exist_ok=False)
    for seed in TRAIN + VALID:
        if seed < 800000:
            source = old / f"bolt_to_tray_s{seed}_clean"
            ep = json.loads((source / "episode.json").read_text())
            if not (
                ep["reproduced"]
                and ep["replay"]["hashes_match"]
                and ep["replay"]["success"]
            ):
                raise ValueError(f"Unverified teacher {seed}")
            journal = source / "steps.jsonl"
            rows = [json.loads(line) for line in journal.read_text().splitlines()]
            if any(
                not r["imitation_ok"]
                or r["applied"] != 1
                or r["injected"]
                or r["step"] != i
                for i, r in enumerate(rows)
            ):
                raise ValueError("Unaligned or intervened clean demonstration")
            meta = dict(
                sent=[r["sent_action"] for r in rows],
                phase=[r["stage"] for r in rows],
                hashes=[r["state_hash"] for r in rows],
                teacher_code=ep["release_code"],
                teacher_model=ep["release_model"],
                source_pack=ep["engine"]["bundle_published_from"],
            )
            probes = []
            for step in [
                0,
                ep["stage_first_step"]["close"],
                ep["stage_first_step"]["lift"],
            ]:
                obs = dict(
                    step=step,
                    proprio=rows[step]["proprio"],
                    instruction=ep["instruction"],
                )
                for name in ["images", "goal"]:
                    obs[name] = {}
                    for role in ["wrist", "left", "right"]:
                        path = (
                            source
                            / name
                            / (
                                f"{role}/{step:04}.jpg"
                                if name == "images"
                                else f"{role}.jpg"
                            )
                        )
                        obs[name][role] = base64.b64encode(path.read_bytes()).decode()
                probes.append(obs)
            with gzip.open(output / f"archive-{seed}.json.gz", "wt") as out:
                json.dump(probes, out)
        else:
            source = fresh / f"bolt_to_tray-{seed}"
            ep = json.loads((source / "episode.json").read_text())
            journal = source / "trajectory.npz"
            if (
                ep["split"] != "validation"
                or not ep["success"]
                or sha256(journal) != ep["trajectory_sha256"]
            ):
                raise ValueError("Fresh validation demonstration changed")
            with np.load(journal, allow_pickle=False) as z:
                meta = dict(
                    sent=z["requested"].tolist(),
                    phase=z["phase"].astype(str).tolist(),
                    hashes=z["hashes"].astype(str).tolist(),
                    source_plan_sha256=sha256(fresh / "plan-v2.json"),
                )
        meta.update(
            seed=seed,
            split="train" if seed in TRAIN else "validation",
            source_episode_sha256=sha256(source / "episode.json"),
            journal_sha256=sha256(journal),
        )
        (output / f"{seed}.json").write_text(json.dumps(meta))
    manifest = {p.name: sha256(p) for p in sorted(output.iterdir())}
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for name in ("old", "fresh", "output"):
        p.add_argument(name, type=Path)
    a = p.parse_args()
    prepare(a.old, a.fresh, a.output)
