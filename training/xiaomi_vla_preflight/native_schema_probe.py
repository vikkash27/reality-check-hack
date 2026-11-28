"""CPU-only native processor/decode and full meta-construction audit."""

import json
import sys
import traceback
from pathlib import Path

import torch
from transformers import AutoConfig, AutoModel, AutoProcessor
from transformers.dynamic_module_utils import get_class_from_dynamic_module

root = Path("/weights/checkpoint")
result = {}
try:
    processor = AutoProcessor.from_pretrained(
        root, trust_remote_code=True, use_fast=False, local_files_only=True
    )
    result["processor"] = {"success": True, "robot_types": processor.list_robot_types()}
    raw = torch.zeros((1, 10, 60))
    decoded = processor.decode_action(raw, robot_type="vlabench_choice")
    stats = json.loads((root / "preprocessor_config.json").read_text())[
        "action_config"
    ]["vlabench_choice"]
    torch.testing.assert_close(
        decoded, torch.tensor(stats["mean"], dtype=torch.float32).unsqueeze(0)
    )
    decoded_ones = processor.decode_action(
        torch.ones_like(raw), robot_type="vlabench_choice"
    )
    want = torch.tensor(stats["mean"], dtype=torch.float32) + torch.tensor(
        stats["std"], dtype=torch.float32
    )
    torch.testing.assert_close(decoded_ones, want.unsqueeze(0))
    mask = processor.get_action_mask("vlabench_choice")
    result["decode"] = {
        "success": True,
        "shape": list(decoded.shape),
        "active_dimensions_first_row": torch.nonzero(mask[0, 0]).flatten().tolist(),
        "zero_decodes_to_mean": True,
        "one_decodes_to_mean_plus_std": True,
    }
except Exception as error:  # noqa: BLE001 - audit records the first actual failure.
    result["processor_or_decode"] = {
        "success": False,
        "error": repr(error),
        "traceback": traceback.format_exc(),
    }
try:
    config = AutoConfig.from_pretrained(
        root, trust_remote_code=True, local_files_only=True
    )
    if "--compat" in sys.argv:
        from compat import install

        model_class = get_class_from_dynamic_module(
            config.auto_map["AutoModel"], root, local_files_only=True
        )
        result["compatibility_changes"] = install(model_class)
    with torch.device("meta"):
        model = AutoModel.from_config(
            config, trust_remote_code=True, attn_implementation="eager"
        )
    model.tie_weights()
    from safetensors import safe_open
    from transformers.cache_utils import DynamicCache

    expected = {k: tuple(v.shape) for k, v in model.state_dict().items()}
    actual = {}
    for shard in sorted(root.glob("model-*.safetensors")):
        with safe_open(shard, framework="pt", device="cpu") as tensor_file:
            actual.update(
                {
                    k: tuple(tensor_file.get_slice(k).get_shape())
                    for k in tensor_file.keys()  # noqa: SIM118 - safetensors is not iterable.
                }
            )
    mismatched = {
        k: [expected[k], actual[k]]
        for k in expected.keys() & actual.keys()
        if expected[k] != actual[k]
    }
    missing = sorted(expected.keys() - actual.keys())
    tied_target = "vlm.model.language_model.embed_tokens.weight"
    tied_alias = (
        missing == ["vlm.lm_head.weight"]
        and tied_target in actual
        and model.get_parameter("vlm.lm_head.weight")
        is model.get_parameter(tied_target)
    )
    result["cache_api"] = {
        "subscriptable": hasattr(DynamicCache, "__getitem__"),
        "has_layers": hasattr(DynamicCache(), "layers"),
    }
    result["model_construction"] = {
        "success": True,
        "fully_accounted": not mismatched
        and not actual.keys() - expected.keys()
        and (not missing or tied_alias),
        "missing_lm_head_is_shared_embedding": tied_alias,
        "parameter_count": sum(p.numel() for p in model.parameters()),
        "expected_tensor_count": len(expected),
        "checkpoint_tensor_count": len(actual),
        "missing": sorted(expected.keys() - actual.keys()),
        "extra": sorted(actual.keys() - expected.keys()),
        "wrong_shapes": mismatched,
    }

except Exception as error:  # noqa: BLE001 - audit records source-runtime compatibility.
    result["model_construction"] = {
        "success": False,
        "error": repr(error),
        "traceback": traceback.format_exc(),
    }
print("RESULT " + json.dumps(result), flush=True)
