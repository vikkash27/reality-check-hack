"""Create measured ONNX sessions with a required CUDA provider by default."""

import ctypes
from functools import lru_cache
import json
import os
from pathlib import Path
import sys
import tempfile


@lru_cache(maxsize=1)
def _driver_has_gpu():
    """Identify a CUDA device independently of torch runtime initialization."""
    if Path("/dev/nvidia0").exists() or Path("/dev/nvhost-ctrl-gpu").exists():
        return True
    try:
        driver = ctypes.CDLL("libcuda.so.1")
    except OSError:
        return False
    count = ctypes.c_int()
    return (driver.cuInit(0) == 0 and driver.cuDeviceGetCount(ctypes.byref(count)) == 0
            and count.value > 0)


def create_session(path):
    try:
        import torch  # Load CUDA libraries before ONNX Runtime resolves them.
    except ImportError:
        torch = None
    import onnxruntime as ort

    cuda = torch.cuda.is_available() if torch is not None else None
    available = ort.get_available_providers()
    require_cuda = bool(cuda) or _driver_has_gpu() or os.environ.get("RC_REQUIRE_CUDA") == "1"
    if cuda is None:
        require_cuda = require_cuda or "CUDAExecutionProvider" in available
    if require_cuda and hasattr(ort, "preload_dlls"):
        ort.preload_dlls()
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
        scratch = Path("/scratch")
        if not scratch.is_dir():
            scratch = Path(tempfile.gettempdir())
        options.profile_file_prefix = str(scratch / f"rc-{os.getpid()}-{Path(path).stem}")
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
