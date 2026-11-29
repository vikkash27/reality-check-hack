"""Append missing release windows from three previously admitted no-washer trajectories."""

import argparse
import base64
import io
import json
import os
import shutil
import subprocess
import sys
import tarfile
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory

from . import cloud

BANK = "5c147828286b0e889d1024f4911ca699a45b7336fbc09da880e5312f180002a0"
REPORT = "decbaf1d658351b8b92962b9c307938d9662e7cf1942bd80857bd46973db82b8"
FRAMES = {
    "expanded-native-mixed-21860420-bolt_bore": 462,
    "expanded-native-nut-21860203-m24": 223,
    "expanded-native-nut-21860205-m24": 215,
}


def replay_tail(eng, ep, shard, previous, frame, out):
    import numpy as np
    from PIL import Image

    from training.playground_fit_data import frame_array, sha256
    from training.transfer_fit_data import validate

    from .collect import WINDOW, Witness, measured, wire_step
    from .jaw_labels import ROLES, require, scene, verified_window

    trajectory = shard / ep["trajectory"]
    require(
        trajectory.resolve().is_relative_to(shard.resolve())
        and sha256(trajectory) == ep["trajectory_sha256"],
        "wrong source trajectory",
    )
    with np.load(trajectory, allow_pickle=False) as stored:
        journal = dict(stored)
    hashes = journal["hashes"] if "hashes" in journal else journal["state_hash"]
    actions = journal["action"]
    require(
        len(journal["requested"])
        == len(hashes)
        == len(actions)
        == ep["steps"]
        == frame + WINDOW,
        "incomplete source horizon",
    )
    old_frame = previous["frame"]
    old_end = old_frame + WINDOW
    require(
        old_frame < frame
        and old_end <= len(actions)
        and actions[old_end - 1, 6] == 0
        and actions[-1, 6] == 1,
        "expected missing release after original window",
    )
    aperture = actions[frame:, 6]
    opened = np.flatnonzero((aperture[:-1] == 0) & (aperture[1:] == 1)) + 1
    require(len(opened) == 1, "expected a single explicit opening in the release tail")
    release_frame = frame + int(opened[0])
    require(
        release_frame >= old_end and "release" in str(journal["phase"][release_frame]),
        "unverified release",
    )
    with closing(scene(eng, ep, trajectory, True)) as env:
        raw = env.reset(ep["seed"], {"profile": "public", "room": ep["room"]})
        require(
            env.state_hash() == ep["initial_hash"]
            and env.spec.sentence() == ep["instruction"]
            and env.task.part(ep["target"]).part.part_id == ep["object_id"],
            "source reset differs",
        )
        witness = Witness(env)
        for i, requested in enumerate(journal["requested"]):
            require(
                measured(raw).tobytes() == journal["state"][i].tobytes(),
                f"state differs at {i}",
            )
            if i == old_frame:
                verified_window(eng, env, shard, previous, raw, journal, True)
            if i == frame:
                packet = eng.schema.encode_obs(env.spec, i, raw, 90)
                require(packet["instruction"] == ep["instruction"], "wrong instruction")
                arrays = {
                    "state": measured(raw).astype(np.float32),
                    "action": actions[i:].astype(np.float32),
                }
                for field, prefix in (("images", "images."), ("goal", "images.goal_")):
                    for role in ROLES:
                        jpeg = base64.b64decode(packet[field][role], validate=True)
                        with Image.open(io.BytesIO(jpeg)) as image:
                            arrays[prefix + role] = frame_array(image)[None]
                with np.load(shard / previous["file"], allow_pickle=False) as old:
                    for role in ROLES:
                        key = "images.goal_" + role
                        require(
                            np.array_equal(old[key], arrays[key]),
                            "goal image differs from source",
                        )
                pre_hash = env.state_hash()
            env.render = i + 1 in {old_frame, frame}
            result, applied = wire_step(eng, env, requested)
            require(
                applied.tobytes() == actions[i].tobytes()
                and env.state_hash() == hashes[i]
                and result.done == (i + 1 == ep["steps"]),
                f"native execution differs at {i}",
            )
            raw = result.obs
        require(
            result.success
            and result.score == ep["score"]
            and env.hold == ep["hold_steps"] >= 6
            and all(g.met and g.at_rest and g.released for g in env.last_eval.goals)
            and not env.protective_stop
            and not witness.exceeded(),
            "native goal, rest, release, or safety gate failed",
        )
        if len(journal["state"]) == len(actions) + 1:
            require(
                measured(raw).tobytes() == journal["state"][-1].tobytes(),
                "final state differs",
            )
        proof = {
            "trajectory_sha256": ep["trajectory_sha256"],
            "steps_replayed": len(actions),
            "pre_action_state_hash": pre_hash,
            "terminal_state_hash": env.state_hash(),
            "native_hold_steps": env.hold,
            "score": float(result.score),
            "substep_peaks": witness.peaks(),
            "previous_window_sha256": previous["sha256"],
            "previous_window_frame": old_frame,
            "release_command_frame": release_frame,
            "goal_met_released_at_rest": True,
            "safety_stop": env.protective_stop,
            "previous_window_images_verified": 6,
            "new_window_frame": frame,
            "source_phases": journal["phase"][frame:].tolist(),
        }
    filename = f"{ep['parent']}-{frame:04d}.npz"
    np.savez_compressed(out / filename, **arrays)
    with np.load(out / filename, allow_pickle=False) as item:
        validate(item)
        require(
            all(np.array_equal(item[k], v) for k, v in arrays.items()),
            "window readback mismatch",
        )
    row = dict(
        previous,
        frame=frame,
        phase=str(journal["phase"][frame]),
        file=filename,
        sha256=sha256(out / filename),
        trajectory_sha256=ep["trajectory_sha256"],
        window_kind="terminal_replay_window",
    )
    return row, proof


def run(args):
    from data_pipeline.sim import engine
    from training.playground_fit_data import sha256

    from .jaw_labels import PACK, read, require

    require(not args.out.exists(), "output directory exists")
    require(
        os.environ.get("RC_SAFETY_STOP") == "enforce",
        "native safety enforcement required",
    )
    require(
        sha256(args.release / "manifest.json") == BANK
        and sha256(args.release / "report.json") == REPORT,
        "unexpected no-washer-v2 source bank",
    )
    bank = read(args.release / "manifest.json")
    report = read(args.release / "report.json")
    require(len(set(args.parent)) == len(args.parent), "repeated parent")
    eng = engine.load()
    runtime = engine.provenance(eng)
    require(runtime["bundle_published_from"] == PACK, "incorrect native pack")
    allowed = {
        s["manifest_sha256"]
        for r in bank["source"]["input_releases"]
        for s in r["input_shards"]
    }
    sources = {}
    for shard in args.shard:
        digest = sha256(shard / "manifest.json")
        require(digest in allowed, "shard outside original bank")
        source = read(shard / "manifest.json")["source"]
        require(
            runtime["mujoco"] == source["runtime"]["mujoco"]
            and runtime["platform"].split("-")[0]
            == source["runtime"]["platform"].split("-")[0],
            "source runtime differs",
        )
        for parent in set(args.parent) & source["episodes"].keys():
            require(parent not in sources, "ambiguous parent source")
            sources[parent] = (shard, digest)
    require(set(sources) == set(args.parent), "missing original parent shard")
    episodes, windows, proofs = {}, [], {}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.out.parent, prefix=".tail-") as temp:
        stage = Path(temp) / "export"
        stage.mkdir()
        for parent in args.parent:
            shard, digest = sources[parent]
            (ep,) = [
                ep
                for ep in report["attempts"]
                if ep["parent"] == parent and ep["accepted"]
            ]
            require(
                ep["split"] == "train"
                and ep["replayed"]
                and ep["physical"]["released"],
                "invalid source",
            )
            old = [w for w in bank["windows"] if w["parent"] == parent]
            require(all(w["frame"] != FRAMES[parent] for w in old), "duplicate window")
            previous = max(old, key=lambda w: w["frame"])
            row, proof = replay_tail(eng, ep, shard, previous, FRAMES[parent], stage)
            proof["source_shard_manifest_sha256"] = digest
            proof["window_sha256"] = row["sha256"]
            proofs[parent] = proof
            episodes[parent] = bank["source"]["episodes"][parent]
            windows.append(row)
        source = {
            k: bank["source"][k] for k in ("fps", "horizon", "camera_order", "action")
        }
        source.update(episodes=episodes, parent_bank_manifest_sha256=BANK)
        write(stage / "manifest.json", {"source": source, "windows": windows})
        write(
            stage / "proof.json",
            {
                "manifest_sha256": sha256(stage / "manifest.json"),
                "parent_bank_manifest_sha256": BANK,
                "parent_bank_report_sha256": REPORT,
                "exporter_sha256": sha256(Path(__file__)),
                "runtime": runtime,
                "parents": proofs,
            },
        )
        require(not args.out.exists(), "output exists")
        stage.rename(args.out)


def write(path, data):
    path.write_text(json.dumps(data, indent=2, sort_keys=True, allow_nan=False) + "\n")


LINUX_RECEIPT = "datasets/expanded-native/v1/receipts/cb2ef56aeadc3597b31899642bbcad22a0d58756b7a33843b29089440b5a7f7a.json"
LINUX_PARENT = "expanded-native-mixed-21860420-bolt_bore"
PREFIX = "datasets/expanded-native/release-tail-v1"


def linux_tail(commit, snapshot_sha, image_id):
    import modal

    from .jaw_labels import read, require

    root = Path("/src")
    identity = cloud.source_identity(root, commit)
    require(identity["files_sha256"] == snapshot_sha, "source snapshot differs")
    volume = modal.Volume.from_name(cloud.VOLUME, environment_name="main")
    with TemporaryDirectory(prefix="release-tail-") as temp:
        stage = Path(temp)
        verified = stage / "input"
        cloud.readback(argparse.Namespace(receipt=LINUX_RECEIPT, out=verified))
        original = read(verified / "receipt.json")
        pack = Path("/pack/engine")
        engine_files = {
            str(p.relative_to(pack)): cloud.digest(p)
            for p in sorted((pack / "rc_engine").rglob("*"))
            if p.is_file() and "__pycache__" not in p.parts
        }
        require(
            original["status"] == "completed"
            and original["provenance"]["pack"] == cloud.PACK
            and original["provenance"]["engine_files"] == engine_files
            and original["provenance"]["engine_lock_sha256"]
            == cloud.digest(pack / "uv.lock"),
            "original collector engine identity differs",
        )
        with tarfile.open(verified / "shard.tar.gz", "r:gz") as archive:
            archive.extractall(stage / "source", filter="data")
        shard = stage / "source/episodes/data"
        require(
            cloud.digest(shard / "manifest.json")
            == original["dataset"]["manifest_sha256"],
            "collection manifest differs",
        )
        out = stage / "export"
        command = [
            sys.executable,
            "-m",
            "data_pipeline.expanded_native.release_tail",
            "--parent",
            LINUX_PARENT,
            "--release",
            "/catalog",
            "--shard",
            str(shard),
            "--out",
            str(out),
        ]
        subprocess.run(command, cwd=root, check=True, timeout=480)
        # The source collection stays in temporary local storage. Publish only these explicit output files.
        names = ["manifest.json", "proof.json", f"{LINUX_PARENT}-0462.npz"]
        require(set(names) == {p.name for p in out.iterdir()}, "unexpected export file")
        outputs = {}
        for name in names:
            path = out / name
            digest = cloud.digest(path)
            address = f"{PREFIX}/linux/{digest}/{name}"
            cloud.upload_verified(volume, path, address)
            outputs[name] = {"sha256": digest, "path": address}
        record = {
            "input_receipt": LINUX_RECEIPT,
            "input_archive": original["archive"]["sha256"],
            "source_files_sha256": snapshot_sha,
            "commit": commit,
            "image_id": image_id,
            "function_call_id": modal.current_function_call_id(),
            "task_id": modal.current_input_id(),
            "volume": cloud.VOLUME,
            "files": outputs,
        }
        receipt = stage / "receipt.json"
        write(receipt, record)
        address = f"{PREFIX}/receipts/{cloud.digest(receipt)}.json"
        cloud.upload_verified(volume, receipt, address)
        return address, record


def launch_linux(args):
    import modal

    from .audit_cloud import audit_image

    if (
        cloud.digest(args.release / "manifest.json") != BANK
        or cloud.digest(args.release / "report.json") != REPORT
    ):
        raise ValueError("Unexpected published catalog")
    pack = args.engine_dir.resolve()
    if (pack.parent / "PUBLISHED_FROM").read_text().strip() != cloud.PACK:
        raise ValueError("Expected pinned public engine")
    profiles = json.loads(
        subprocess.check_output(
            [sys.executable, "-m", "modal", "profile", "list", "--json"], text=True
        )
    )
    if not any(row["active"] and row["workspace"] == cloud.OWNER for row in profiles):
        raise ValueError("Select the vikkash27 Modal workspace")
    args.out.mkdir(parents=True, exist_ok=False)
    revision = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=cloud.REPO, text=True
    ).strip()
    with TemporaryDirectory(prefix="release-tail-snapshot-") as temp:
        snapshot = Path(temp)
        for name in cloud.SOURCE_DIRS:
            shutil.copytree(
                cloud.REPO / name,
                snapshot / name,
                ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
            )
        identity = cloud.source_identity(snapshot, revision)
        image = audit_image(modal, pack, snapshot)
        for name in ("manifest.json", "report.json"):
            image = image.add_local_file(args.release / name, "/catalog/" + name)
        app = modal.App("rc-no-washer-release-tail-v1")
        remote = app.function(
            image=image,
            cpu=(1, 1),
            memory=(6144, 6144),
            max_containers=1,
            single_use_containers=True,
            scaledown_window=2,
            timeout=600,
            retries=0,
            include_source=False,
        )(linux_tail)
        with modal.enable_output(), app.run(environment_name="main"):
            handle = remote.spawn(revision, identity["files_sha256"], image.object_id)
            write(
                args.out / "launch.json",
                {
                    "input_receipt": LINUX_RECEIPT,
                    "call_id": handle.object_id,
                    "app_id": app.app_id,
                },
            )
            address, record = handle.get()
        write(args.out / "receipt.json", record)
        if cloud.digest(args.out / "receipt.json") != Path(address).stem:
            raise ValueError("Receipt content address mismatch")
        volume = modal.Volume.from_name(cloud.VOLUME, environment_name="main")
        export = args.out / "export"
        export.mkdir()
        expected = {"manifest.json", "proof.json", f"{LINUX_PARENT}-0462.npz"}
        if record["files"].keys() != expected:
            raise ValueError("Unexpected remote output files")
        for name, meta in record["files"].items():
            path = export / name
            with path.open("xb") as stream:
                for block in volume.read_file(meta["path"]):
                    stream.write(block)
            if cloud.digest(path) != meta["sha256"]:
                raise ValueError("Export readback mismatch for " + name)
        print(address, export, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--release", type=Path, required=True)
    parser.add_argument("--shard", type=Path, action="append")
    parser.add_argument("--parent", choices=FRAMES, action="append")
    parser.add_argument(
        "--modal",
        action="store_true",
        help="Export only the original Linux bolt tail on one CPU.",
    )
    parser.add_argument(
        "--engine-dir", type=Path, help="Pinned participant engine for the Modal image."
    )
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.modal:
        if not args.engine_dir or args.shard or args.parent:
            parser.error(
                "--modal requires --engine-dir and selects its own immutable source shard and parent"
            )
        launch_linux(args)
    else:
        if not args.shard or not args.parent:
            parser.error("local native replay requires --shard and --parent")
        run(args)
