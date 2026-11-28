"""Atomic immutable snapshot packager and offline verifier for UR12e FLUX exports.

Produces a complete ``/weights``-compatible snapshot directory containing:
  - ``policy_config.json`` (consumed by ``policy.entrypoint:TeamPolicy`` and ``FluxBackend``)
  - ``export_manifest.json`` (immutable provenance + SHA-256 checksums, written last)
  - ``model/`` (exported FLUX model weights and local-only config, no Hub IDs)
  - ``encoders/`` (bundled frozen ``video_vae.safetensors`` and ``text_encoder/``)
  - optional ``adapter/`` (for ``lerobot_flux3`` PEFT LoRA snapshots)

Writes into a sibling staging directory and atomically renames into ``output_dir``
so evaluators never observe a partially written export. Refuses to overwrite an
existing snapshot directory.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
from typing import Any, Mapping

from policy.backends.flux import (
    CANONICAL_CURRENT_VIEWS,
    FORBIDDEN_SNAPSHOT_SUFFIXES,
    JOINT_NAMES,
    UR12E_ACTION_DIM,
    UR12E_EMBODIMENT,
    UR12E_FPS,
    UR12E_STATE_DIM,
    parse_flux_config,
    sha256_file,
    validate_upstream_checkpoint_config,
    verify_export_manifest,
)
from training.ur12e_contract import verify_no_double_differencing


@dataclass(frozen=True)
class SnapshotProvenance:
    code_revision: str
    dataset_repo: str
    dataset_revision: str
    parent_split: str
    label_provenance: str
    base_model_repo: str
    base_model_revision: str
    upstream_code_repo: str
    upstream_code_revision: str
    training_step: int | None = None
    weight_profile: str = "model"
    notes: str = ""


def _scan_forbidden_entries(root: Path) -> list[str]:
    errors: list[str] = []
    for path in sorted(root.rglob("*")):
        rel = path.relative_to(root).as_posix()
        if path.is_symlink():
            errors.append(f"Symlinks are forbidden in snapshot: {rel}")
            continue
        if path.is_file() and path.suffix.lower() in FORBIDDEN_SNAPSHOT_SUFFIXES:
            errors.append(f"Forbidden file format in snapshot ({path.suffix}): {rel}")
    return errors


def _copy_tree_no_symlinks(src: Path, dst: Path) -> None:
    if src.is_symlink():
        raise ValueError(f"Source path cannot be a symlink: {src}")
    dst.mkdir(parents=True, exist_ok=True)
    for item in sorted(src.rglob("*")):
        rel = item.relative_to(src)
        if item.is_symlink():
            raise ValueError(f"Source tree contains forbidden symlink: {item}")
        target = dst / rel
        if item.is_dir():
            target.mkdir(parents=True, exist_ok=True)
        elif item.is_file():
            if item.suffix.lower() in FORBIDDEN_SNAPSHOT_SUFFIXES:
                raise ValueError(f"Source tree contains forbidden file format: {item}")
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(item, target)


def _rewrite_model_config_offline(model_dir: Path, runtime: str) -> tuple[str, dict[str, Any]]:
    cfg_name = "config.native.json" if (runtime == "flux_action" and (model_dir / "config.native.json").is_file()) else "config.json"
    cfg_path = model_dir / cfg_name
    if not cfg_path.is_file():
        raise FileNotFoundError(f"Exported model directory is missing {cfg_name}: {model_dir}")
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    if not isinstance(cfg, dict):
        raise ValueError(f"{cfg_name} must be a JSON object")
    # Ensure no Hub references remain inside the exported model config (KSI-009).
    cfg["video_vae_id"] = "../encoders/video_vae.safetensors"
    cfg["text_encoder_id"] = "../encoders/text_encoder"
    if cfg.get("attn_mode") == "flash":
        cfg["attn_mode"] = "torch"
    if runtime == "flux_action":
        cfg["trunk_weights"] = None
    cfg_path.write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")

    # If BFL's manifest.json is present inside model/, update its config hash so
    # FluxActionPolicy.from_pretrained's internal checksum verification stays valid.
    bfl_manifest_path = model_dir / "manifest.json"
    if runtime == "flux_action" and bfl_manifest_path.is_file():
        bfl_manifest = json.loads(bfl_manifest_path.read_text(encoding="utf-8"))
        if isinstance(bfl_manifest, dict) and isinstance(bfl_manifest.get("sha256"), dict):
            bfl_manifest["sha256"][cfg_name] = sha256_file(cfg_path)
            bfl_manifest_path.write_text(json.dumps(bfl_manifest, indent=2) + "\n", encoding="utf-8")

    return cfg_name, cfg


def build_policy_config(
    *,
    runtime: str,
    action_semantics: str,
    label_provenance: str,
    chunk_size: int = 16,
    camera_layout: str = "droid",
    camera_keys: tuple[str, ...] = CANONICAL_CURRENT_VIEWS,
    goal_mode: str = "none",
    adapter_subdir: str | None = None,
    gripper_calibration: Mapping[str, Any] | None = None,
    sampler: Mapping[str, Any] | None = None,
    natten_backend: str = "flex-fna",
    attn_mode: str = "torch",
    dtype: str = "bfloat16",
    device: str = "auto",
    prepare_inference: bool = False,
    compile_dit: bool = False,
    offload_text_encoder: bool = False,
) -> dict[str, Any]:
    """Construct a complete UR12e ``policy_config.json`` dictionary."""
    return {
        "config_version": 1,
        "backend": "flux",
        "chunk_size": chunk_size,
        "purpose": "ur12e_flux3_action_policy",
        "flux": {
            "schema_version": 1,
            "runtime": runtime,
            "embodiment": UR12E_EMBODIMENT,
            "action_semantics": action_semantics,
            "label_provenance": label_provenance,
            "model_subdir": "model",
            "video_vae_path": "encoders/video_vae.safetensors",
            "text_encoder_dir": "encoders/text_encoder",
            "adapter_subdir": adapter_subdir,
            "camera_layout": camera_layout,
            "camera_keys": list(camera_keys),
            "goal_mode": goal_mode,
            "fps": UR12E_FPS,
            "action_dim": UR12E_ACTION_DIM,
            "state_dim": UR12E_STATE_DIM,
            "joint_names": list(JOINT_NAMES),
            "gripper_calibration": dict(gripper_calibration or {"mode": "identity", "scale": 1.0, "offset": 0.0}),
            "natten_backend": natten_backend,
            "attn_mode": attn_mode,
            "dtype": dtype,
            "device": device,
            "prepare_inference": prepare_inference,
            "compile_dit": compile_dit,
            "offload_text_encoder": offload_text_encoder,
            "sampler": dict(sampler or {
                "name": "cosmos_unipc",
                "num_inference_steps": 4,
                "sampler_shift": 5.0,
                "guidance_scale": 4.0,
                "guidance_scale_action": 1.0,
                "inference_seed": 0,
            }),
            "verify_checksums": True,
            "verify_image_hw": True,
        },
    }


def export_immutable_snapshot(
    *,
    output_dir: str | Path,
    model_src: str | Path,
    video_vae_src: str | Path,
    text_encoder_src: str | Path,
    policy_config: Mapping[str, Any],
    provenance: SnapshotProvenance,
    adapter_src: str | Path | None = None,
) -> Path:
    """Assemble and atomically publish an immutable ``/weights`` snapshot directory."""
    dest = Path(output_dir).expanduser().resolve()
    if dest.exists():
        raise FileExistsError(
            f"Refusing to overwrite existing immutable snapshot directory: {dest}"
        )
    dest.parent.mkdir(parents=True, exist_ok=True)

    model_src_p = Path(model_src).expanduser().resolve()
    vae_src_p = Path(video_vae_src).expanduser().resolve()
    text_src_p = Path(text_encoder_src).expanduser().resolve()
    adapter_src_p = Path(adapter_src).expanduser().resolve() if adapter_src is not None else None

    if not model_src_p.is_dir():
        raise FileNotFoundError(f"Model source directory missing: {model_src_p}")
    if not vae_src_p.is_file():
        raise FileNotFoundError(f"Video VAE weights file missing: {vae_src_p}")
    if not text_src_p.is_dir():
        raise FileNotFoundError(f"Text encoder directory missing: {text_src_p}")
    if adapter_src_p is not None and not adapter_src_p.is_dir():
        raise FileNotFoundError(f"Adapter source directory missing: {adapter_src_p}")

    staging = Path(tempfile.mkdtemp(prefix=f".staging-{dest.name}-", dir=str(dest.parent)))
    try:
        _copy_tree_no_symlinks(model_src_p, staging / "model")
        (staging / "encoders").mkdir(parents=True, exist_ok=True)
        if vae_src_p.is_symlink():
            raise ValueError(f"Video VAE source cannot be a symlink: {vae_src_p}")
        shutil.copy2(vae_src_p, staging / "encoders/video_vae.safetensors")
        _copy_tree_no_symlinks(text_src_p, staging / "encoders/text_encoder")
        if adapter_src_p is not None:
            _copy_tree_no_symlinks(adapter_src_p, staging / "adapter")

        flux_block = policy_config.get("flux")
        if not isinstance(flux_block, Mapping):
            raise ValueError("policy_config must include a 'flux' mapping")
        runtime = str(flux_block.get("runtime"))
        cfg_name, upstream_cfg = _rewrite_model_config_offline(staging / "model", runtime)

        # Write policy_config.json and validate full backend + no-double-differencing contract.
        cfg_out = staging / "policy_config.json"
        cfg_out.write_text(json.dumps(policy_config, indent=2) + "\n", encoding="utf-8")

        flux_cfg = parse_flux_config(staging, policy_config)
        validate_upstream_checkpoint_config(flux_cfg, upstream_cfg)
        upstream_param = (
            str(upstream_cfg.get("action_parameterization", "absolute"))
            if runtime == "flux_action"
            else str(upstream_cfg.get("action_representation", "absolute"))
        )
        verify_no_double_differencing(
            action_semantics=flux_cfg.action_semantics,
            runtime=flux_cfg.runtime,
            upstream_action_param=upstream_param,
            use_relative_actions=bool(upstream_cfg.get("use_relative_actions", False)),
        )

        forbidden = _scan_forbidden_entries(staging)
        if forbidden:
            raise ValueError("Snapshot failed safety scan: " + "; ".join(forbidden))

        # Checksum key metadata and model files (and all files inside staging).
        hashes: dict[str, str] = {}
        for path in sorted(staging.rglob("*")):
            if path.is_file():
                rel = path.relative_to(staging).as_posix()
                hashes[rel] = sha256_file(path)

        manifest = {
            "format_version": 1,
            "kind": "rc_flux_snapshot",
            "embodiment": flux_cfg.embodiment,
            "runtime": flux_cfg.runtime,
            "action_semantics": flux_cfg.action_semantics,
            "label_provenance": flux_cfg.label_provenance,
            "model_config_file": f"model/{cfg_name}",
            "provenance": {
                "code_revision": provenance.code_revision,
                "dataset_repo": provenance.dataset_repo,
                "dataset_revision": provenance.dataset_revision,
                "parent_split": provenance.parent_split,
                "label_provenance": provenance.label_provenance,
                "base_model_repo": provenance.base_model_repo,
                "base_model_revision": provenance.base_model_revision,
                "upstream_code_repo": provenance.upstream_code_repo,
                "upstream_code_revision": provenance.upstream_code_revision,
                "training_step": provenance.training_step,
                "weight_profile": provenance.weight_profile,
                "notes": provenance.notes,
            },
            "sha256": hashes,
        }
        (staging / "export_manifest.json").write_text(
            json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
        )

        # Final verification before atomic publish.
        verify_export_manifest(staging, flux_cfg)
        os.replace(staging, dest)
        return dest
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise


def verify_snapshot(snapshot_dir: str | Path) -> dict[str, Any]:
    """Verify an exported snapshot directory against all offline, UR12e, and checksum gates."""
    root = Path(snapshot_dir).expanduser().resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"Snapshot directory missing: {root}")
    forbidden = _scan_forbidden_entries(root)
    if forbidden:
        raise ValueError("Snapshot contains forbidden entries: " + "; ".join(forbidden))
    policy_config_path = root / "policy_config.json"
    if not policy_config_path.is_file():
        raise FileNotFoundError(f"Missing policy_config.json: {policy_config_path}")
    policy_config = json.loads(policy_config_path.read_text(encoding="utf-8"))
    flux_cfg = parse_flux_config(root, policy_config)
    cfg_name = (
        "config.native.json"
        if flux_cfg.runtime == "flux_action" and (flux_cfg.model_dir / "config.native.json").is_file()
        else "config.json"
    )
    upstream_cfg = json.loads((flux_cfg.model_dir / cfg_name).read_text(encoding="utf-8"))
    validate_upstream_checkpoint_config(flux_cfg, upstream_cfg)
    manifest = verify_export_manifest(root, flux_cfg)
    return {
        "snapshot": str(root),
        "runtime": flux_cfg.runtime,
        "embodiment": flux_cfg.embodiment,
        "action_semantics": flux_cfg.action_semantics,
        "label_provenance": flux_cfg.label_provenance,
        "camera_layout": flux_cfg.camera_layout,
        "camera_keys": list(flux_cfg.camera_keys),
        "goal_mode": flux_cfg.goal_mode,
        "chunk_size": flux_cfg.chunk_size,
        "verified_files": len((manifest or {}).get("sha256", {})),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    p_verify = sub.add_parser("verify", help="Verify an exported UR12e FLUX snapshot")
    p_verify.add_argument("--snapshot", required=True, type=Path)

    args = parser.parse_args(argv)
    if args.command == "verify":
        summary = verify_snapshot(args.snapshot)
        print(json.dumps(summary, indent=2))
        return 0
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
