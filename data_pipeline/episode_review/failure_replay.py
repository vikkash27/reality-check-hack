"""Re-render a recorded mixed practice failure only after exact native replay checks."""

import argparse
import json
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from data_pipeline.sim.engine import load
from training.flux_goals import ROLES
from training.playground_fit_data import sha256

from .store import digest, locked, read, write


def render_failure(manifest, episode, out, engine_dir, producer_root=None):
    from .media import _render
    from .native import _read

    doc = read(manifest)
    if digest(doc) != manifest.parent.name:
        raise ValueError("Unbound practice manifest")
    row = next((r for r in doc["episodes"] if r["episode_hash"] == episode), None)
    if (
        not row
        or row["gate"] != "critic_recovery"
        or row["split"] != "train"
        or row.get("source_role") != "teacher"
    ):
        raise ValueError("Expected a reviewed training failure")
    root = Path(doc["sources"]["native_root"]).resolve()
    source = row["source"]
    shard = _read(root, source["shard"])
    path = _read(shard, source["episode"])
    if sha256(path) != source["episode_sha256"]:
        raise ValueError("Changed episode journal")
    meta = read(path)
    trajectory = _read(shard, source["trajectory"])
    if (
        sha256(trajectory) != source["trajectory_sha256"]
        or meta["accepted"] is not False
    ):
        raise ValueError("Missing rejected trajectory binding")
    if producer_root is not None:
        import data_pipeline

        data_pipeline.__path__.append(str((producer_root / "data_pipeline").resolve()))
    from data_pipeline.expanded_native import mixed
    from data_pipeline.expanded_native.collect import (
        Witness,
        measured,
        record_frame,
        wire_step,
    )

    pack_revision = (engine_dir.parent / "PUBLISHED_FROM").read_text().strip()
    if pack_revision != row["asset_provenance"]["native_pack_revision"]:
        raise ValueError("Native practice pack revision mismatch")
    eng = load(engine_dir)
    seed, room = row["seed"], meta["room"]
    _, forks, expected_room = mixed.plan(seed)
    fork = next(f for f in forks if f[-1] == row["family"])
    if expected_room != room or fork[2] != meta["instruction"]:
        raise ValueError("Instruction or room mismatch in native mixed generator")
    out = out.resolve()
    folder = out / "frames" / episode
    with locked(out / "locks" / episode):
        attest_path = folder / "replay.json"
        if not attest_path.exists():
            folder.parent.mkdir(parents=True, exist_ok=True)
            with (
                TemporaryDirectory(dir=folder.parent) as tmp,
                np.load(trajectory, allow_pickle=False) as tr,
            ):
                stage = Path(tmp) / "frames"
                stage.mkdir()
                frames = sorted({*range(0, meta["steps"], 8), meta["steps"] - 1})
                hashes = {}
                with closing(mixed.environment(eng, seed, fork, render=True)) as env:
                    raw = env.reset(seed, {"profile": "public", "room": room})
                    if env.state_hash() != meta["initial_hash"]:
                        raise ValueError("Native reset hash mismatch")
                    witness = Witness(env)
                    contact_events = []
                    previous_contacts = {}
                    target = meta["target"]
                    reset_z = float(env.part_pose(target)[0][2])
                    first_lift = None
                    for i, request in enumerate(tr["requested"]):
                        if not np.array_equal(measured(raw), tr["state"][i]):
                            raise ValueError(f"Measured robot state diverged at {i}")
                        if i in frames:
                            packet = record_frame(eng, env, raw, stage, i)
                            if i == 0:
                                reset_views = packet
                            hashes[str(i)] = {
                                role: sha256(stage / f"{i}-{role}.jpg")
                                for role in ROLES
                            }
                        env.render = i + 1 in frames
                        result, applied = wire_step(eng, env, request)
                        if (
                            applied.tobytes() != tr["action"][i].tobytes()
                            or env.state_hash() != tr["state_hash"][i]
                            or result.done
                            != (meta["native_done"] and i + 1 == meta["steps"])
                        ):
                            raise ValueError(f"Native physical replay diverged at {i}")
                        contacts = {
                            part: len(pads)
                            for part, pads in witness.observe(env).items()
                        }
                        if contacts != previous_contacts:
                            contact_events.append(
                                {"post_step": i + 1, "part_pad_counts": contacts}
                            )
                            previous_contacts = contacts
                        rise = float(env.part_pose(target)[0][2]) - reset_z
                        if (
                            first_lift is None
                            and contacts.get(target) == 2
                            and rise >= 0.025
                        ):
                            first_lift = {
                                "post_step": i + 1,
                                "target": target,
                                "rise_m": rise,
                            }
                        raw = result.obs
                    if (
                        env.protective_stop != meta["protective_stop"]
                        or witness.peaks() != meta["substep_peaks"]
                        or (bool(result.success), float(result.score))
                        != (meta["native_success"], meta["score"])
                    ):
                        raise ValueError("Terminal score, outcome or safety mismatch")
                attestation = {
                    "episode_hash": episode,
                    "action_hash": row["action_hash"],
                    "reset_hash": row["reset_hash"],
                    "trajectory_sha256": source["trajectory_sha256"],
                    "contact_witness": {
                        "source": "post-step native pad-to-part contacts",
                        "events": contact_events,
                        "first_bilateral_25mm_lift": first_lift,
                    },
                    "fps": 20,
                    "frames": frames,
                    "frame_sha256": hashes,
                    "goal_sha256": reset_views["goals"],
                    "reset_views": reset_views,
                    "matched_applied_rows": len(tr["requested"]),
                    "matched_state_hashes": len(tr["state_hash"]),
                    "terminal_outcome_and_safety_matched": True,
                    "producer_sha256": {
                        "mixed.py": sha256(Path(mixed.__file__)),
                        "collect.py": sha256(
                            Path(mixed.__file__).with_name("collect.py")
                        ),
                    },
                    "pack_revision": pack_revision,
                }
                write(stage / "replay.json", attestation)
                stage.rename(folder)
        attestation = read(attest_path)
        replay_media = {
            "folder": str(folder),
            "frames": attestation["frames"],
            "reset_views": attestation["reset_views"],
            "attestation": {"file": str(attest_path), "sha256": sha256(attest_path)},
        }
        clip = _render(row, root, out, digest(doc), replay_media=replay_media)
        with locked(out):
            index = out / "inventory.json"
            inventory = (
                read(index)
                if index.exists()
                else {
                    "schema": "native-six-view-media/v1",
                    "review_manifest": str(manifest.resolve()),
                    "review_manifest_sha256": digest(doc),
                    "clips": [],
                }
            )
            if inventory["review_manifest_sha256"] != digest(doc):
                raise ValueError("Failure wave refers to another review manifest")
            clips = {c["episode_hash"]: c for c in inventory["clips"]}
            clips[episode] = clip
            inventory.update(count=len(clips), clips=[clips[k] for k in sorted(clips)])
            write(index, inventory, immutable=False)
        return clip


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--episode", required=True)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--engine-dir", required=True, type=Path)
    parser.add_argument("--producer-root", type=Path)
    args = parser.parse_args()
    print(
        json.dumps(
            render_failure(
                args.manifest,
                args.episode,
                args.out,
                args.engine_dir,
                args.producer_root,
            )
        )
    )
