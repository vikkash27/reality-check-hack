"""Reuse the frozen benchmark's simulate function with actual CUDA inference."""
from hashlib import sha256
import json
import os
from pathlib import Path
import time

root = Path("/scratch")
root.mkdir(exist_ok=True)
(root / "egl.json").write_text(json.dumps({
    "file_format_version":"1.0.0","ICD":{"library_path":"libEGL_nvidia.so.0"}}))
os.environ.update(MUJOCO_GL="egl", PYOPENGL_PLATFORM="egl", RC_RENDER_OFFSAMPLES="0",
                  __EGL_VENDOR_LIBRARY_FILENAMES__="/scratch/egl.json", RC_SAFETY_STOP="enforce")
import benchmark
import torch
from training.pure_vla.model import load_policy

EXPECTED = "093539de0c5633194670ddb1399b03bbd2d8956c574f8a2d0995d84199b58cfb"
path = Path("/weights/runs/pure-vla-346f02e587/trained/model.pt")
assert sha256(path.read_bytes()).hexdigest() == EXPECTED
assert Path("/pack/PUBLISHED_FROM").read_text().strip() == benchmark.PACK
torch.set_num_threads(2)
start = time.monotonic()
model = load_policy(path, "cuda")
torch.cuda.synchronize()
results = dict(pack=benchmark.PACK, checkpoint=EXPECTED, gpu=torch.cuda.get_device_name(),
               model_load_s=time.monotonic()-start, render_backend="egl", protective_stop="enforce", cases=[])
for case in benchmark.native_cases():
    if case[0] in (7688102, 7688103, 7688104, 7688105):
        row = benchmark.simulate(model, case, 6)
        results["cases"].append(row)
        (root/"terminal.json").write_text(json.dumps(results, indent=2, allow_nan=False))
        print(json.dumps({k:row[k] for k in ("seed","initiated","target_contact","bilateral_lift_ticks","transferred",
                                             "placed","peak_tcp_force_n","stops","steps","native_act_s")}), flush=True)
assert len(results["cases"]) == 4
