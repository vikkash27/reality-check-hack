"""Verify the offline trained modular entrant without publishing or submitting anything."""

import argparse
import hashlib
import json
import math
import re
import subprocess
import sys
from pathlib import Path
from uuid import uuid4

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
PUBLIC = {(task, seed) for task in ("bolt_to_tray", "bolt_and_nut_to_fixture") for seed in range(4)}
ACT_BUDGET = 60


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_json(path):
    return json.loads(path.read_bytes())


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def tree_hashes(root, *, ignore_hf_cache=False):
    files = {}
    for path in sorted(root.rglob("*")):
        relative = path.relative_to(root)
        if ignore_hf_cache and relative.parts[0] == ".cache":
            continue
        require(not path.is_symlink(), f"Symlink is not allowed: {path}")
        if path.is_file():
            files[relative.as_posix()] = sha(path)
    return files


def load_pack(path):
    config = read_json(ROOT / "configs/participant_pack.json")
    require(
        (path / "PUBLISHED_FROM").read_text().strip() == config["published_from"],
        "Bundle does not match the current participant pack",
    )
    release = path / "runtime/release.json"
    require(
        sha(release) == config["reference_files"]["runtime/release.json"],
        "Bundle runtime manifest does not match the pinned digest",
    )
    sys.path.insert(0, str(path))
    import practice  # Initialise the bundle-selected rc_runner and rc_checks paths.

    require(
        Path(practice.__file__).is_relative_to(path),
        "Loaded practice from outside the pinned bundle",
    )
    return release, config["published_from"]


def asset_check(kind, filename, receipt_path, weights, *, production):
    record = read_json(receipt_path)
    require(
        record.get("schema") == "modular-perception-onnx-v1"
        and record.get("status") == "PASS"
        and record.get("task") == kind,
        f"{kind}: expected a passing B export receipt",
    )
    require(
        record.get("production_eligible") is production,
        f"{kind}: export eligibility does not match this gate",
    )
    require(
        record["input"]["shape"] == [1, 3, 640, 640]
        and record["input"]["dtype"] == "float32"
        and record["input"]["color"] == "RGB"
        and record["opset"] == 17
        and record["batch"] == 1
        and all(record[key] is False for key in ("half", "dynamic", "nms")),
        f"{kind}: unexpected export options",
    )
    training = record["training_manifest"]
    counts = training["dataset_counts"]
    require(
        training["dataset_sha256"] == record["snapshot_sha256"] and counts["train"] > 0 and counts["val"] > 0,
        f"{kind}: export does not identify its training and validation snapshot",
    )
    if production:
        require(
            sum(counts.values()) >= 3000 and len(record["heldout_inference"]) >= 3,
            f"{kind}: expected the certified 3k+ production tranche and B’s RGB checks",
        )
    path = (weights / filename).resolve()
    require(
        path.is_relative_to(weights) and path.suffix == ".onnx" and path.is_file(),
        f"{kind}: missing ONNX inside /weights",
    )
    require(
        sha(path) == record["onnx_sha256"],
        f"{kind}: mounted ONNX hash differs from B receipt",
    )
    return {
        "file": filename,
        "sha256": record["onnx_sha256"],
        "export_sha256": sha(receipt_path),
        "dataset_sha256": record["snapshot_sha256"],
        "checkpoint_sha256": record["source_checkpoint_sha256"],
    }


def prepare_candidate(args, release):
    import rc_checks
    from practice import checks_run, provenance
    from rc_runner.launch import finalize_submission_tree

    require(re.fullmatch("[0-9a-f]{40}", args.commit), "Use the full release Git commit SHA")
    git = provenance.resolve_git(args.repo)
    require(
        git.sha == args.commit and not git.dirty,
        "Use a clean checkout of the release commit",
    )
    stage = provenance.export_commit(args.repo, git.sha, args.out / "submission")
    source_hashes = tree_hashes(stage)
    require(
        source_hashes == read_json(args.source_receipt)["participant_sha256"],
        "Release commit differs from C's source-only export",
    )
    manifest = read_json(stage / "manifest.json")
    require(
        manifest["contract"] == "v0" and manifest["schema_version"] == 3 and ":" in manifest["entry_point"],
        "Expected a schema 3 class policy",
    )
    require(
        sha(stage / "scripts/selftest.py") == sha(args.pack / "starter/scripts/selftest.py"),
        "Committed self-test differs from the participant pack",
    )
    require(
        not (args.weights / ".cache").exists(),
        "Remove the download cache from the /weights mount",
    )
    weight_hashes = tree_hashes(args.weights)
    require(
        weight_hashes == read_json(args.weights_hashes),
        "Weights differ from the pinned snapshot hashes",
    )

    model_manifest = read_json(args.weights / "modular_perception.json")
    require(
        model_manifest["schema"] == "modular-perception-onnx-v1",
        "Unsupported installed C perception manifest",
    )
    assets = {}
    for kind, receipt in (("segment", args.segment_export), ("pose", args.pose_export)):
        item = model_manifest[kind]
        assets[kind] = asset_check(kind, item["file"], receipt, args.weights, production=True)
        require(
            item["sha256"] == assets[kind]["sha256"],
            f"{kind}: C's manifest disagrees with B's receipt",
        )
    require(
        assets["segment"]["sha256"] != assets["pose"]["sha256"],
        "Expected two distinct ONNX files",
    )

    checks = checks_run.run_checks(stage, args.weights, rc_checks.load_release(release))
    (args.out / "packaging.log").write_text("\n".join(checks.lines()) + "\n")
    require(checks.ok, "Organiser packaging checks failed. See packaging.log")
    finalize_submission_tree(stage)
    require(
        tree_hashes(stage) == source_hashes,
        "Export includes files stripped by the judged runner",
    )
    return stage, assets, source_hashes, weight_hashes, rc_checks.tree_sha256(stage)


def docker_run(args, image, source, basename, python_args, timeout):
    from rc_runner import launch
    from rc_runner.policy_limits import PolicyLimits

    limits = PolicyLimits()
    name = "rc-h-" + uuid4().hex[:12]
    flags = launch.policy_run_args(
        name=name,
        labels=(),
        image_ref=image,
        submission_dir=str(source),
        weights_dir=str(args.weights),
        memory=limits.policy_memory,
        cpus=limits.policy_cpus,
        pids_limit=limits.policy_pids_limit,
        user=launch.SUBMISSION_UID_GID,
        shm_size=limits.policy_shm_size,
        log_max_size=limits.policy_log_max_size,
        log_max_files=limits.policy_log_max_files,
        scratch_size=limits.policy_scratch_size,
        gpus=args.gpus,
        extra_args=(),
        network="none",
    )
    mounts = []
    if basename == "forward.log":
        samples = args.pack / "starter/scripts/sample_obs"
        mounts = [
            "--mount", f"type=bind,src={HERE},dst=/verify,readonly",
            "--mount", f"type=bind,src={samples},dst=/official_samples,readonly",
        ]
    cmd = [
        limits.docker_bin,
        "run",
        "--rm",
        "--platform",
        args.platform,
        *flags[:-1],
        "--entrypoint",
        "/bin/sh",
        "--workdir",
        "/submission",
        *mounts,
        image,
        "-c",
        'mkdir -p "$TMPDIR" && exec python "$@"',
        "rc-h",
        *python_args,
    ]
    log = args.out / basename
    with log.open("w") as handle:
        try:
            result = subprocess.run(
                cmd,
                check=False,
                stdout=handle,
                stderr=subprocess.STDOUT,
                timeout=timeout,
            )
        except subprocess.TimeoutExpired:
            subprocess.run(
                [limits.docker_bin, "rm", "-f", name],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                check=False,
            )
            raise
    require(result.returncode == 0, f"Offline image check failed. See {log}")
    return log.read_text()


def check_practice(args, release, expected, weight_hashes):
    import os

    runner = args.pack / "runner/.venv/bin/python"
    work_dir = args.out / "public-work"
    cmd = [
        str(runner),
        "-m",
        "practice",
        "run",
        "--repo",
        str(args.repo),
        "--release",
        str(release),
        "--work-dir",
        str(work_dir),
        "--engine",
        args.engine,
        "--tasks",
        "bolt_to_tray,bolt_and_nut_to_fixture",
        "--seeds",
        "0-3",
        "--judged",
        "--scenario-seconds",
        str(ACT_BUDGET),
        "--policy-ready-timeout",
        "1800",
        "--gpus",
        args.gpus,
    ]
    if args.model:
        cmd += ["--model", args.model, "--revision", args.revision]
    else:
        cmd += ["--weights-dir", str(args.weights)]
    # Bound the host job to the published total run limit. The runner handles resource cleanup.
    with (
        (args.out / "public.json").open("w") as stdout,
        (args.out / "public.log").open("w") as stderr,
    ):
        result = subprocess.run(
            cmd,
            check=False,
            cwd=args.pack,
            stdout=stdout,
            stderr=stderr,
            timeout=5400,
            env={**os.environ, "HF_TOKEN": "", "HF_HUB_DISABLE_IMPLICIT_TOKEN": "1"},
        )
    require(result.returncode == 0, "Official public practice failed. See public.log")
    report = read_json(args.out / "public.json")
    provenance = report["provenance"]
    require(
        all(provenance[key] == value for key, value in expected.items()),
        "Practice does not match verified code, tree and runtime provenance",
    )
    if args.model:
        from practice.provenance import parse_model

        require(
            provenance["hf_sha"] == args.revision and provenance["hf_repo"] == parse_model(args.model).repo_id,
            "Practice used an unexpected HF model or revision",
        )
        practiced_weights = work_dir / "weights" / args.revision
    else:
        require(
            provenance["hf_sha"] is None and Path(provenance["weights_dir"]) == args.weights,
            "Public practice used a different local weights path",
        )
        practiced_weights = args.weights
    require(
        tree_hashes(practiced_weights, ignore_hf_cache=True) == weight_hashes,
        "The practice weights differ from the verified offline weights",
    )
    rows = report["episodes"]
    require(
        {(row["task"], row["seed"]) for row in rows} == PUBLIC and len(rows) == len(PUBLIC),
        "Public practice must include exactly both tasks and seeds 0–3",
    )
    successes = sum(row["success"] is True for row in rows)
    require(successes >= 6, f"Public practice gate failed at {successes}/8 successes")
    require(
        all(
            row["act"]["total_s"] <= ACT_BUDGET
            and not row.get("failure_code")
            and row["end_reason"] != "act_budget_exceeded"
            for row in rows
        ),
        "Public practice had a runtime error or exceeded the cumulative /act budget",
    )
    return {
        "successes": successes,
        "episodes": rows,
        "hf_revision": provenance["hf_sha"],
    }


def check_held_out(path, commit, source_hashes, weight_hashes):
    manifest_path = ROOT / "configs/modular_coverage/manifest.json"
    manifest = read_json(manifest_path)
    held = {task["task_id"] for task in manifest["tasks"] if task["v1_split"] == "held_out"}
    expected = {(task, seed) for task in held for seed in range(900000, 900008)}
    require(
        len(expected) == 160,
        "Authored held-out case bank differs from the agreed 20 x 8",
    )

    setup = read_json(path / "summary.json")
    controller = setup["controller"]
    config = setup["case_config"]
    require(
        setup["protocol"] == "modular-coverage-physics-v1"
        and setup["manifest_sha256"] == sha(manifest_path)
        and config["safety"] == "enforce"
        and config["profile"] == "eval"
        and config["max_steps"] == 1200,
        "Held-out evidence does not use the frozen coverage manifest, eval settings and full cap",
    )
    require(
        controller["kind"] == "observation_only_policy"
        and controller["revision"] == commit
        and controller["files_sha256"] == source_hashes
        and controller["weight_sha256"] == weight_hashes,
        "Held-out evidence did not use the verified observation-only source and weights",
    )
    rows = [json.loads(line) for line in (path / "episodes.jsonl").read_text().splitlines()]
    indexed = {(row["task"], row["seed"]): row for row in rows}
    require(
        len(indexed) == len(rows) == config["expected"] and expected <= indexed.keys(),
        "Held-out evidence has missing or duplicate cases",
    )
    rows = [indexed[case] for case in sorted(expected)]
    successes = [row for row in rows if row["success"] is True]
    require(successes, "Held-out coverage gate failed at 0/160")
    require(
        all(row["steps"] > 0 and len(row["reset_view_sha256"]) == 6 for row in successes),
        "A claimed held-out success lacks rollout steps or observation provenance",
    )
    fields = (
        "task",
        "seed",
        "success",
        "steps",
        "precision",
        "end_reason",
        "failure_code",
    )
    return {
        "successes": len(successes),
        "attempts": len(rows),
        "summary_sha256": sha(path / "summary.json"),
        "episodes_sha256": sha(path / "episodes.jsonl"),
        "episodes": [{key: row.get(key) for key in fields} for row in rows],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("pilot", "verify", "practice"))
    parser.add_argument("--pack", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--pose-export", type=Path, required=True)
    parser.add_argument("--segment-export", type=Path)
    parser.add_argument(
        "--repo",
        type=Path,
        help="Separate clean checkout of C's source-only release commit",
    )
    parser.add_argument("--commit")
    parser.add_argument("--source-receipt", type=Path)
    parser.add_argument(
        "--weights-hashes",
        type=Path,
        help="Independent JSON mapping snapshot-relative path to SHA-256",
    )
    parser.add_argument("--platform", required=True, choices=("linux/arm64", "linux/amd64"))
    parser.add_argument("--gpus", default="none")
    parser.add_argument("--engine", default="http://127.0.0.1:8090")
    parser.add_argument("--held-out", type=Path, help="E’s held-out harness evidence directory")
    parser.add_argument("--model", help="Published HF model ID for optional pinned practice download")
    parser.add_argument("--revision", help="Full HF revision")
    parser.add_argument(
        "--price-estimate-usd",
        type=float,
        default=0.0,
        help="Cumulative H cost plus reservation for this run, $25 maximum",
    )
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    try:
        require(
            math.isfinite(args.price_estimate_usd) and 0 <= args.price_estimate_usd <= 25,
            "H cost plus reservation exceeds the $25 lane limit",
        )
        require(
            bool(args.model) == bool(args.revision) and (not args.model or args.mode == "practice"),
            "--model and --revision apply together to practice only",
        )
        if args.revision:
            require(
                re.fullmatch("[0-9a-f]{40}", args.revision),
                "Use a full Hugging Face revision",
            )
        pilot = args.mode == "pilot"
        require(not (pilot and args.held_out), "--held-out applies to a trained candidate")
        require(
            pilot
            or all(
                (
                    args.segment_export,
                    args.repo,
                    args.commit,
                    args.source_receipt,
                    args.weights_hashes,
                )
            ),
            "Production verification requires --segment-export, --repo, --commit, --source-receipt and --weights-hashes",
        )
        args.pack, args.weights, args.out = (path.resolve() for path in (args.pack, args.weights, args.out))
        require(args.weights.is_dir(), "Missing /weights input directory")
        release, bundle_revision = load_pack(args.pack)
        image_info = read_json(release)["image"]
        platform_digest = image_info["platform_digests"][args.platform]
        image = f"{image_info['repository']}@{platform_digest}"
        args.out.mkdir(parents=True)
        if pilot:
            source = args.pack / "starter"
            assets = {
                "pose": asset_check(
                    "pose",
                    "pose.onnx",
                    args.pose_export,
                    args.weights,
                    production=False,
                )
            }
            weight_hashes = tree_hashes(args.weights)
        else:
            args.repo = args.repo.resolve()
            source, assets, source_hashes, weight_hashes, tree_digest = prepare_candidate(args, release)
        models = {kind: item["file"] for kind, item in assets.items()}
        probe = docker_run(
            args,
            image,
            source,
            "forward.log",
            [
                "-I",
                "/verify/probe.py",
                json.dumps(models),
                *(["--pilot"] if pilot else []),
            ],
            1800,
        )
        report = {
            "mode": args.mode,
            "platform": args.platform,
            "bundle_revision": bundle_revision,
            "image": image,
            "assets": assets,
            "weights_sha256": weight_hashes,
            "projected_h_cost_usd": args.price_estimate_usd,
            "probe": json.loads(
                next(line.removeprefix("RC_H_PROBE ") for line in probe.splitlines() if line.startswith("RC_H_PROBE "))
            ),
        }
        require(
            tree_hashes(args.weights) == weight_hashes,
            "Weights changed during offline verification",
        )
        if not pilot:
            selfcheck = docker_run(
                args,
                image,
                source,
                "selfcheck.log",
                [
                    "-I",
                    "-m",
                    "rc_runtime",
                    "--selfcheck",
                    "--submission",
                    "/submission",
                ],
                1800,
            )
            test = docker_run(
                args,
                image,
                source,
                "selftest.log",
                ["-I", "/submission/scripts/selftest.py", "--weights", "/weights"],
                1800,
            )
            require(
                test.splitlines()[-1].strip() == "ALL PASS",
                "Official self-test did not return ALL PASS",
            )
            expected = {
                "git_sha": args.commit,
                "tree_sha256": tree_digest,
                "image_platform_digest": platform_digest,
                "image_manifest_digest": image_info["manifest_digest"],
            }
            report.update(
                provenance=expected,
                participant_sha256=source_hashes,
                selftest="ALL PASS",
                selfcheck=selfcheck.strip(),
            )
            if args.held_out:
                report["held_out"] = check_held_out(args.held_out, args.commit, source_hashes, weight_hashes)
            if args.mode == "practice":
                report["public"] = check_practice(args, release, expected, weight_hashes)
        (args.out / "verification.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    except (
        ImportError,
        KeyError,
        OSError,
        StopIteration,
        ValueError,
        subprocess.SubprocessError,
    ) as exc:
        parser.exit(1, f"FAILED: {exc}\n")
    print(f"{'RUNTIME ONLY' if pilot else 'VERIFIED'}: {args.out / 'verification.json'}")


if __name__ == "__main__":
    main()
