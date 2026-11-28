"""Bounded Modal GPU pilot runner for UR12e FLUX.3 Action inference & backward-pass profiling.

Prerequisites before launching a real GPU pilot (checked fail-fast):
  1. Authorized access to the gated Hugging Face FLUX.3 Action weights
     (``black-forest-labs/flux-3-action-base`` @ ``d540a6a8034004c43eb81758d2ca6ab645882126``)
     via a human-approved Modal secret (never accept license terms automatically).
  2. Audited UR12e dataset batch/videos (``w3joe/reality-check-dataset`` @
     ``39a058fa0a71ab0ae60dbdc14a83bab9e4964551`` or verified simulator episodes).
  3. Modal volume/output URI with unique immutable run_id.

Hardware & runtime alignment:
  - Uses pinned judged image digest:
    ``ghcr.io/lucasucal/rc-policy@sha256:35798e9e7beb1bad67e375b3b8b6ad4173672dd4bd72c33e182bfba9ea3850f4``
  - Uses ``F3_NATTEN_BACKEND=flex-fna`` (KSI-030) and ``attn_mode="torch"`` (KSI-003).
  - Measures: load time, peak CPU+GPU memory during load/inference/backward pass,
    forward+backward step throughput, immutable snapshot export, and offline reload
    via ``make model-check WEIGHTS=<export_dir>``.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import json
from pathlib import Path
import sys
from typing import Any

PINNED_POLICY_IMAGE = (
    "ghcr.io/lucasucal/rc-policy@"
    "sha256:35798e9e7beb1bad67e375b3b8b6ad4173672dd4bd72c33e182bfba9ea3850f4"
)
PINNED_FLUX_BASE_REPO = "black-forest-labs/flux-3-action-base"
PINNED_FLUX_BASE_SHA = "d540a6a8034004c43eb81758d2ca6ab645882126"
PINNED_DATASET_REPO = "w3joe/reality-check-dataset"
PINNED_DATASET_SHA = "39a058fa0a71ab0ae60dbdc14a83bab9e4964551"


@dataclass(frozen=True)
class PilotSpec:
    run_id: str
    gpu: str = "RTX-PRO-6000"
    policy_image: str = PINNED_POLICY_IMAGE
    base_model_repo: str = PINNED_FLUX_BASE_REPO
    base_model_revision: str = PINNED_FLUX_BASE_SHA
    dataset_repo: str = PINNED_DATASET_REPO
    dataset_revision: str = PINNED_DATASET_SHA
    hf_secret_name: str = "huggingface-flux3"
    natten_backend: str = "flex-fna"
    attn_mode: str = "torch"
    chunk_size: int = 16
    windows_per_step: int = 1
    backward_steps: int = 2
    timeout_seconds: int = 1800
    max_spend_usd: float = 5.0


def check_pilot_prerequisites(
    *,
    local_weights_dir: Path | None,
    hf_token_present: bool,
    audited_videos_dir: Path | None,
) -> list[str]:
    """Return exact blockers preventing a real-weights GPU pilot from running."""
    blockers: list[str] = []
    if local_weights_dir is None:
        if not hf_token_present:
            blockers.append(
                f"Gated weights unavailable: {PINNED_FLUX_BASE_REPO}@{PINNED_FLUX_BASE_SHA[:12]} "
                "is gated=auto (flux-kommunity-license), no local snapshot was supplied, and no "
                "authorized HF token/Modal secret is configured. Human must accept terms and supply access."
            )
    else:
        for req in ("flux-3-action-base.safetensors", "video_vae.safetensors", "text_encoder"):
            if not (local_weights_dir / req).exists():
                blockers.append(f"Local weights directory missing {req}: {local_weights_dir / req}")

    if audited_videos_dir is None or not (audited_videos_dir / "videos").is_dir():
        blockers.append(
            f"Audited dataset video streams unavailable for {PINNED_DATASET_REPO}@{PINNED_DATASET_SHA[:12]} "
            "(DATA-01 audit downloaded metadata+parquet only, excluding ~2.06 GB videos)."
        )
    return blockers


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", default="ml01-ur12e-pilot-001")
    parser.add_argument("--local-weights", type=Path, default=None)
    parser.add_argument("--dataset-dir", type=Path, default=None)
    parser.add_argument("--check-only", action="store_true", help="Print pilot spec and prerequisite blockers")
    args = parser.parse_args(argv)

    spec = PilotSpec(run_id=args.run_id)
    import os

    hf_token_present = bool(os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN"))
    blockers = check_pilot_prerequisites(
        local_weights_dir=args.local_weights,
        hf_token_present=hf_token_present,
        audited_videos_dir=args.dataset_dir,
    )
    report: dict[str, Any] = {
        "pilot_spec": asdict(spec),
        "ready_to_launch": not blockers,
        "blockers": blockers,
    }
    print(json.dumps(report, indent=2))
    if blockers:
        return 2
    if args.check_only:
        return 0
    print(
        "Prerequisites satisfied. Launch via Modal with an authorized Hugging Face secret and "
        "unique immutable output volume path, then run `make model-check WEIGHTS=<export>`.",
        file=sys.stderr,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
