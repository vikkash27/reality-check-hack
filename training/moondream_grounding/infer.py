"""Run native 2025-06-21 Moondream APIs with a fully local pinned snapshot."""

import argparse
import hashlib
import importlib
import json
import os
import resource
from pathlib import Path
import sys
from time import perf_counter
import types

from constants import MODEL_SHA, REMOTE_MODEL


def load_local(root):
    import torch
    from safetensors.torch import load_file
    from tokenizers import Tokenizer

    stage = root / "moondream_snapshot"
    package = types.ModuleType("moondream_snapshot")
    package.__path__ = [str(stage)]
    sys.modules[package.__name__] = package
    implementation = importlib.import_module("moondream_snapshot.moondream")
    config = importlib.import_module("moondream_snapshot.config")
    tokenizer = Tokenizer.from_file(str(root / "starmie.json"))

    class OfflineTokenizer:
        @staticmethod
        def from_pretrained(name):
            if name != "moondream/starmie-v1":
                raise ValueError(f"Unexpected tokenizer {name}")
            return tokenizer

    implementation.Tokenizer = OfflineTokenizer
    configuration = json.loads((stage / "config.json").read_text())["config"]
    with torch.device("cuda"):
        model = implementation.MoondreamModel(
            config.MoondreamConfig.from_dict(configuration), setup_caches=False,
        )
    weights = load_file(stage / "model.safetensors", device="cuda")
    if all(key.startswith("model.") for key in weights):
        weights = {key.removeprefix("model."): value for key, value in weights.items()}
    model.load_state_dict(weights, strict=True, assign=True)
    model.requires_grad_(False).eval()
    model._setup_caches()
    return model


def main():
    os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")
    sys.dont_write_bytecode = True
    if Path("/scratch").is_dir():
        Path("/scratch/xdg/torch/kernels").mkdir(parents=True, exist_ok=True)
    from PIL import Image
    import torch

    parser = argparse.ArgumentParser()
    parser.add_argument("packet", nargs="+", type=Path)
    parser.add_argument("--weights", type=Path, default=Path("/weights" + REMOTE_MODEL))
    args = parser.parse_args()
    started = perf_counter()
    torch.manual_seed(0)
    model = load_local(args.weights)
    torch.cuda.synchronize()
    print("LOADED " + json.dumps(dict(model_sha=MODEL_SHA, device=torch.cuda.get_device_name(),
        torch=torch.__version__, model_s=perf_counter()-started, weight_path=str(args.weights),
        parameter_count=sum(p.numel() for p in model.parameters()), trainable=0)), flush=True)
    with torch.inference_mode():
        for packet in args.packet:
            for row in json.loads(packet.read_text()):
                jpeg = packet.parent / row["image"]
                started = perf_counter()
                with Image.open(jpeg) as decoded:
                    encoded = model.encode_image(decoded.convert("RGB"))
                torch.cuda.synchronize()
                encode_ms = (perf_counter()-started)*1000
                results = {}
                for query in row["queries"]:
                    started = perf_counter()
                    method = getattr(model, query["method"])
                    result = method(encoded, query["prompt"], settings={"max_objects": query["max_objects"]})
                    torch.cuda.synchronize()
                    results[query["id"]] = dict(value=result, ms=(perf_counter()-started)*1000)
                print("INFERRED " + json.dumps(dict(split=packet.parent.name, image=row["image"], encode_ms=encode_ms,
                    image_sha256=hashlib.sha256(jpeg.read_bytes()).hexdigest(),
                    peak_cuda_bytes=torch.cuda.max_memory_allocated(), results=results),
                    allow_nan=False), flush=True)
    print("RESOURCES " + json.dumps(dict(peak_host_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        peak_cuda_allocated_bytes=torch.cuda.max_memory_allocated(),
        peak_cuda_reserved_bytes=torch.cuda.max_memory_reserved())), flush=True)


if __name__ == "__main__":
    main()
