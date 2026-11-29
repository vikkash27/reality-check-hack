"""Create measured ONNX sessions with a required CUDA provider by default."""

import json
import os
from pathlib import Path
import sys
import tempfile


def create_session(path):
    try:
        import torch  # Load CUDA libraries before ONNX Runtime resolves them.
    except ImportError:
        torch = None
    import onnxruntime as ort

    cuda = torch.cuda.is_available() if torch is not None else None
    if cuda is not False and hasattr(ort, "preload_dlls"):
        ort.preload_dlls()
    available = ort.get_available_providers()
    require_cuda = cuda if cuda is not None else "CUDAExecutionProvider" in available
    if require_cuda and "CUDAExecutionProvider" not in available:
        raise RuntimeError(f"CUDA ONNX provider unavailable for {path}: {available}")
    providers = [
        provider
        for provider in ("CUDAExecutionProvider", "CPUExecutionProvider")
        if provider in available and (require_cuda or provider == "CPUExecutionProvider")
    ]
    options = ort.SessionOptions()
    options.intra_op_num_threads = (
        min(4, len(os.sched_getaffinity(0))) if hasattr(os, "sched_getaffinity") else 4
    )
    options.inter_op_num_threads = 1
    if require_cuda:
        options.enable_profiling = True
        options.profile_file_prefix = str(Path(tempfile.gettempdir()) / f"rc-{Path(path).stem}")
    session = ort.InferenceSession(str(path), options, providers=providers)
    actual = session.get_providers()
    print(
        json.dumps({"onnx_model": str(path), "providers": actual,
                    "torch_cuda": cuda, "cpu_replay_allowed": not require_cuda}),
        file=sys.stderr,
        flush=True,
    )
    if require_cuda and (not actual or actual[0] != "CUDAExecutionProvider"):
        raise RuntimeError(f"ONNX session fell back from CUDA for {path}: {actual}")
    session.disable_fallback()
    return session

def verify_warmup(model, session):
    """Check detector convolution placement on the graph that actually ran."""
    if session.get_providers()[0] != "CUDAExecutionProvider":
        return
    path = Path(session.end_profiling())
    try:
        events = json.loads(path.read_bytes())
    finally:
        path.unlink(missing_ok=True)
    providers = {
        args["provider"] for event in events
        if (args := event.get("args", {})).get("provider")
        and "conv" in args.get("op_name", "").lower()
    }
    print(json.dumps({"onnx_model": model, "convolution_providers": sorted(providers)}),
          file=sys.stderr, flush=True)
    if providers != {"CUDAExecutionProvider"}:
        raise RuntimeError(f"{model}: warmup convolution providers {providers}, expected CUDA")
