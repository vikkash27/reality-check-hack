"""Strict local reconstruction of the public robot-pretrained motor and vision weights."""

import json
from pathlib import Path


def load_base(root, device):
    from lerobot.policies.smolvla.configuration_smolvla import SmolVLAConfig
    from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy

    root = Path(root)
    cfg = SmolVLAConfig.from_pretrained(root / "base", local_files_only=True)
    # The robot checkpoint contains the VLM and the motor expert. Reconstruct
    # modules from the local processor config before loading all trained tensors.
    cfg.vlm_model_name = str(root / "processor")
    cfg.load_vlm_weights = False
    cfg.device = str(device)
    return SmolVLAPolicy.from_pretrained(
        root / "base", config=cfg, strict=True, local_files_only=True
    )


if __name__ == "__main__":
    import importlib.metadata as md
    import sys
    import time

    started = time.monotonic()
    policy = load_base(sys.argv[1], "cpu")
    print(
        json.dumps(
            {
                "parameters": sum(p.numel() for p in policy.parameters()),
                "lerobot": md.version("lerobot"),
                "transformers": md.version("transformers"),
                "motor_head": list(policy.model.action_out_proj.weight.shape),
                "load_seconds": time.monotonic() - started,
            }
        ),
        flush=True,
    )
