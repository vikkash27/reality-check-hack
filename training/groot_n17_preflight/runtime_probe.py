"""Record concrete import compatibility in the unmodified judged runtime."""

import importlib
import importlib.metadata
import json
import sys
import traceback

sys.path.insert(0, "/source")
result = {"versions": {}, "imports": {}}
for name in (
    "torch",
    "torchvision",
    "transformers",
    "diffusers",
    "albumentations",
    "dm-tree",
    "tyro",
    "omegaconf",
    "peft",
):
    try:
        result["versions"][name] = importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        result["versions"][name] = None
for module in (
    "gr00t.model.gr00t_n1d7.gr00t_n1d7",
    "transformers.models.qwen3_vl.modeling_qwen3_vl",
):
    try:
        importlib.import_module(module)
        result["imports"][module] = {"success": True}
    except Exception as error:  # noqa: BLE001 - the probe records the first import failure.
        result["imports"][module] = {
            "success": False,
            "error": repr(error),
            "traceback": traceback.format_exc(),
        }
print("RESULT " + json.dumps(result), flush=True)
