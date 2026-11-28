"""Check every public GR00T checkpoint tensor against the corrected architecture on meta."""

import dataclasses
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, "/source")
root = Path("/weights")
import torch
from gr00t.configs.model.gr00t_n1d7 import Gr00tN1d7Config
from gr00t.model.gr00t_n1d7.gr00t_n1d7 import Gr00tN1d7
from safetensors import safe_open
from transformers import (
    Qwen3VLConfig,
    Qwen3VLForConditionalGeneration,
    Qwen3VLProcessor,
)

started = time.monotonic()
processor = Qwen3VLProcessor.from_pretrained(
    root / "public_qwen_processor", local_files_only=True
)
qwen = Qwen3VLConfig.from_pretrained(
    root / "public_qwen_processor", local_files_only=True
)
qwen._attn_implementation = "sdpa"
Qwen3VLForConditionalGeneration.from_pretrained = classmethod(
    lambda cls, *args, **kwargs: cls(qwen).to(dtype=torch.bfloat16).eval()
)
Qwen3VLProcessor.from_pretrained = classmethod(lambda cls, *args, **kwargs: processor)
raw = json.loads((root / "checkpoint/config.json").read_text())
raw.update(
    use_flash_attention=False,
    tune_llm=False,
    tune_visual=False,
    backbone_trainable_params_fp32=False,
)
fields = {field.name for field in dataclasses.fields(Gr00tN1d7Config)}
config = Gr00tN1d7Config(**{k: v for k, v in raw.items() if k in fields})
for key, value in raw.items():
    if key not in fields:
        setattr(config, key, value)
with torch.device("meta"):
    model = Gr00tN1d7(config, transformers_loading_kwargs={"local_files_only": True})
expected = {key: tuple(value.shape) for key, value in model.state_dict().items()}
checkpoint = {}
for shard in sorted((root / "checkpoint").glob("model-*.safetensors")):
    with safe_open(shard, framework="pt", device="cpu") as archive:
        checkpoint.update(
            {key: tuple(archive.get_slice(key).get_shape()) for key in archive.keys()}  # noqa: SIM118 - safetensors is not iterable.
        )
missing = sorted(expected.keys() - checkpoint.keys())
extra = sorted(checkpoint.keys() - expected.keys())
wrong = {
    key: [expected[key], checkpoint[key]]
    for key in expected.keys() & checkpoint.keys()
    if expected[key] != checkpoint[key]
}
result = {
    "missing": missing,
    "extra": extra,
    "wrong_shapes": wrong,
    "expected_count": len(expected),
    "checkpoint_count": len(checkpoint),
    "preserved_extra_config_keys": sorted(raw.keys() - fields),
    "elapsed_s": time.monotonic() - started,
}
print("RESULT " + json.dumps(result), flush=True)
if missing or extra or wrong:
    raise RuntimeError("Full architecture precheck failed")
