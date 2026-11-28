"""Audit both size classes and read a successful same-layout pair through FLUX's CPU input path."""

import argparse
import base64
import json
import subprocess
from collections import Counter
from pathlib import Path

import numpy as np

from training.flux_goals import STREAMS
from training.playground_fit import make_batch, read_manifest
from training.transfer_data_audit import audit
from training.transfer_fit import observation
from training.transfer_fit_data import validate

from .bridge import BASE_PANEL
from .common import HERE, REPO, ROLES, SEEDS, SIZES, dump, sha


def read_pair(root, legacy_windows, seed):
    from training.grey_kit_adapter.model import wire_batch

    rows, _, arrays = read_manifest([legacy_windows, root / "windows"])
    pair = []
    for size in SIZES:
        (row,) = [
            r
            for r in rows
            if r["seed"] == seed and r["variant"] == f"m{size}" and r["frame"] == 0
        ]
        files = root / "episodes" / str(seed) / str(size)
        folder = files / "jpeg"
        meta = json.loads((files / "episode.json").read_text())
        # The approach trainer's online preprocessor takes public JPEGs and proprio only.
        packet = {
            group: {
                r: base64.b64encode(
                    (folder / f"{prefix}-{r}.jpg").read_bytes()
                ).decode()
                for r in ROLES
            }
            for group, prefix in (("images", "0"), ("goal", "goal"))
        }
        packet["proprio"] = meta["initial"]["proprio"]
        public = wire_batch(packet)
        array = arrays[row["file"]]
        validate(array)
        visual = observation(row, array, "cpu")
        for key in STREAMS:
            np.testing.assert_array_equal(public[key], visual[key].numpy())
        np.testing.assert_array_equal(
            np.asarray(public["state"], dtype="f4"), array["state"]
        )
        bc = make_batch(row, arrays)
        with np.load(files / "trajectory.npz", allow_pickle=False) as journal:
            np.testing.assert_array_equal(
                bc["action"][0].numpy(), journal["action"][:16].astype("f4")
            )
        pair.append(
            {
                "row": row["file"],
                "instruction": visual["task"][0],
                "streams": list(STREAMS),
                "camera_shape": list(visual[STREAMS[0]].shape),
                "state_shape": list(visual["state"].shape),
                "action_shape": list(bc["action"].shape),
                "target_verified": True,
                "public_wire_matches_all_six": True,
            }
        )
    return pair


def report(root, shared, baseline, learner, output):
    import training

    learner_commit = "0fff0c1f604b2c2f4bdb4929c6642d967a0db707"
    for module in ("model", "controller"):
        rel = f"training/grey_kit_adapter/{module}.py"
        pinned = subprocess.check_output(
            ["git", "show", f"{learner_commit}:{rel}"], cwd=REPO
        )
        if (learner / rel).read_bytes() != pinned:
            raise ValueError("Unrecognised approach reader")
    training.__path__.insert(0, str(learner / "training"))
    path = root / "windows/manifest.json"
    doc = json.loads(path.read_text())
    eps = list(doc["source"]["episodes"].values())
    rows = doc["windows"]
    plan = json.loads((HERE / "evidence/panel.json").read_text())
    base = json.loads((baseline / "panel.json").read_text())
    approach = json.loads((root / "approach/panel.json").read_text())
    if (
        sha(baseline / "panel.json") != BASE_PANEL
        or approach["validation"] != base["validation"]
    ):
        raise ValueError("Validation list changed")

    def val(panel):
        return [r for r in panel["rows"] if r["split"] == "validation"]

    if val(base) != val(approach):
        raise ValueError("Validation windows changed")
    old = shared / "flux-lead-data/pilot100/initial-layouts.json"
    layouts = json.loads(old.read_text())
    held_out = {
        r["parent"]: r["initial_hash"] for r in layouts if r["split"] == "validation"
    }
    if not set(base["validation"]).issubset(held_out):
        raise ValueError("Missing frozen validation fingerprints")
    seeds = {e["seed"] for e in eps}
    resets = {e["initial"]["physics"] for e in eps}
    if (
        seeds != set(SEEDS)
        or len(eps) != len(seeds) * 2
        or len(resets) != len(seeds)
        or seeds.intersection(plan["excluded_seed_ids"])
        or resets.intersection(plan["excluded_reset_hashes"])
        or resets.intersection(held_out.values())
    ):
        raise ValueError("Incomplete or overlapping training bank")
    bank = audit([path])
    if any(v["cross_split"] for v in bank["split_overlap"].values()):
        raise ValueError("Split overlap")
    admitted = [e for e in eps if e["admitted"]]
    per_size = {}
    for size in SIZES:
        attempted = [e for e in eps if e["size"] == size]
        positive = [e for e in attempted if e["admitted"]]
        field = f"m{size}"
        per_size[field] = {
            "attempts": len(attempted),
            "admitted": len(positive),
            "windows": sum(e["windows"] for e in positive),
            "settled_posture_attempts": dict(
                Counter(e["settled_postures"][field] for e in attempted)
            ),
            "admitted_postures": dict(
                Counter(e["settled_postures"][field] for e in positive)
            ),
            "admitted_rooms": dict(Counter(e["room"] for e in positive)),
            "source_matches": dict(
                Counter(e["selection"]["status"] for e in attempted)
            ),
            "failures": dict(
                Counter(e["failure"] for e in attempted if not e["admitted"])
            ),
        }
    successes = Counter(e["seed"] for e in admitted)
    paired_seed = min(k for k, count in successes.items() if count == 2)
    legacy = shared / "flux-lead-data/windows-v1"
    baseline_path = shared / "flux-lead-data/size-pilot/windows/manifest.json"
    pilot = json.loads(baseline_path.read_text())
    result = {
        "manifest_sha256": sha(path),
        "panel_sha256": doc["source"]["panel_sha256"],
        "teacher": doc["source"]["teacher_commit"],
        "participant": doc["source"]["participant_commit"],
        "runtime": doc["source"]["runtime"],
        "weights": doc["source"]["weights"],
        "baseline": {
            "manifest_sha256": sha(baseline_path),
            "by_variant": dict(Counter(r["variant"] for r in pilot["windows"])),
        },
        "by_size": per_size,
        "paired_layouts": len(seeds),
        "usable_parents": len(successes),
        "both_successful": sum(n == 2 for n in successes.values()),
        "replayed_steps": sum(e["steps"] for e in eps),
        "protective_stops": sum(bool(e["stop"]) for e in eps),
        "windows": len(rows),
        "unique_window_hashes": len({r["sha256"] for r in rows}),
        "unique_current_inputs": bank["unique_current_inputs"],
        "goal_informative_groups": bank["different_condition_and_action_groups"],
        "matched_current_different_goals": bank["different_condition_groups"],
        "archive": {
            "volume": "reality-check-flux3-pilot",
            "sha256": sha(root / "windows.tar"),
        },
        "ignored_journals": "episodes/<seed>/<size>/trajectory.npz",
        "coverage": {
            "room_layouts": dict(Counter(c["room"] for c in plan["cases"])),
            "distractors": dict(
                Counter(c["specs"]["24"]["parts"][2]["part"] for c in plan["cases"])
            ),
        },
        "exclusion": {
            "compared_seeds": len(plan["excluded_seed_ids"]),
            "compared_states": len(plan["excluded_reset_hashes"]),
            "seed_overlap": 0,
            "reset_overlap": 0,
            "matched_image_goal_pairs": len(seeds),
            "dex12_validation_parents": len(base["validation"]),
            "pilot_validation_resets": len(held_out),
        },
        "approach": {
            "learner_revision": learner_commit,
            "base_panel_sha256": BASE_PANEL,
            "combined_panel_sha256": sha(root / "approach/panel.json"),
            "base_rows": len(base["rows"]),
            "added_rows": len(approach["rows"]) - len(base["rows"]),
            "total_train_parents": len(approach["train"]),
            "frozen_validation_windows": len(val(base)),
            "cpu_readback": read_pair(root, legacy, paired_seed),
        },
        "repeat": json.loads(
            (root / f"replicate-{paired_seed}/verified.json").read_text()
        )["replications"],
    }
    result["archive"]["path"] = (
        "datasets/dex11-nut-rgb/" + result["archive"]["sha256"] + "/windows.tar"
    )
    for artifact in ("approach", "journals"):
        archive_sha = sha(root / (artifact + ".tar"))
        result["archive"][artifact] = {
            "sha256": archive_sha,
            "path": f"datasets/dex11-nut-rgb/{archive_sha}/{artifact}.tar",
        }
    dump(output, result)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "shared", "baseline", "learner", "output"):
        cli.add_argument(key, type=Path)
    report(**vars(cli.parse_args()))
