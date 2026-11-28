"""Measure native custom-model import compatibility in exact v13."""

import importlib
import importlib.metadata
import json
import sys
import traceback
import types

package = types.ModuleType("xm_checkpoint")
package.__path__ = ["/snapshot"]
sys.modules["xm_checkpoint"] = package
result = {"versions": {}, "imports": {}}
for item in ("torch", "transformers", "torchvision", "flash-attn"):
    try:
        result["versions"][item] = importlib.metadata.version(item)
    except importlib.metadata.PackageNotFoundError:
        result["versions"][item] = None
for name in ("configuration_mibot", "modeling_mibot", "processing_mibot"):
    try:
        importlib.import_module("xm_checkpoint." + name)
        result["imports"][name] = {"success": True}
    except Exception as error:  # noqa: BLE001 - first import failure is the experiment result.
        result["imports"][name] = {
            "success": False,
            "error": repr(error),
            "traceback": traceback.format_exc(),
        }
print("RESULT " + json.dumps(result), flush=True)
