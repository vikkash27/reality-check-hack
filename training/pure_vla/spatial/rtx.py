"""One exact RTX check with an actual SDK observation and separately identified terminal trials."""
import base64
from functools import lru_cache
from hashlib import sha256
import io
import json
import os
from pathlib import Path
import shutil
import sys
import time

root=Path(sys.argv[3]) if len(sys.argv)>3 else Path("/scratch")
root.mkdir(parents=True,exist_ok=True)
if len(sys.argv)>3:
    cache=root/"cuda-cache"
    cache.mkdir()
    os.environ["CUDA_CACHE_PATH"]=str(cache)
egl=root/"egl.json"
egl.write_text(json.dumps({"file_format_version":"1.0.0","ICD":{"library_path":"libEGL_nvidia.so.0"}}))
os.environ.update(MUJOCO_GL="egl",PYOPENGL_PLATFORM="egl",RC_RENDER_OFFSAMPLES="0",
                  __EGL_VENDOR_LIBRARY_FILENAMES__=str(egl),RC_SAFETY_STOP="enforce")

import numpy as np
from PIL import Image
import torch
import benchmark
from training.pure_vla.rtx_check import observation
if os.environ.get("RC_EVALUATION_POLICY") == "grounded":
    from .grounded.participant import GroundedParticipant as Participant
else:
    from .participant import SpatialParticipant as Participant

torch.set_num_threads(2)
volume=Path("/existing")
checkpoint=volume/sys.argv[1]
expected=sys.argv[2]
if sha256(checkpoint.read_bytes()).hexdigest()!=expected:
    raise ValueError("Cloud-selected checkpoint identity changed")
if Path("/pack/PUBLISHED_FROM").read_text().strip()!=benchmark.PACK:
    raise ValueError("Engine pin mismatch")
weights=root/"weights"
weights.mkdir()
shutil.copyfile(checkpoint,weights/"model.pt")
os.environ["RC_WEIGHTS_DIR"]=str(weights)
obs=observation(volume)
start=time.monotonic()
participant=Participant()
participant.load()
torch.cuda.synchronize()
report=dict(checkpoint=expected,pack=benchmark.PACK,gpu=torch.cuda.get_device_name(),load_s=time.monotonic()-start)
times=[]
first=None
for _ in range(200):
    start=time.monotonic()
    wire=json.dumps(participant.act(obs),allow_nan=False)
    times.append(time.monotonic()-start)
    if first is None:
        first=wire
    assert wire==first
report.update(cold_s=times[0],warm_p50_s=float(np.median(times[1:])),warm_p95_s=float(np.percentile(times[1:],95)),
              cumulative_200_calls_s=sum(times),peak_gpu_bytes=torch.cuda.max_memory_allocated(),http_transport=False,
              runtime_torch=str(torch.__version__),six_native_jpegs=True,repeated_identical_input=True,cases=[])
print("SDK",json.dumps(report),flush=True)


@lru_cache(maxsize=64)
def rgb(encoded):
    with Image.open(io.BytesIO(base64.b64decode(encoded,validate=True))) as im:
        return np.asarray(im.convert("RGB").resize((96,54),Image.Resampling.BILINEAR))


benchmark.rgb=rgb
cases=benchmark.native_cases()[1:]
for case in cases:
    out=benchmark.simulate(participant.model,case,6)
    report["cases"].append(out)
    (root/"spatial-rtx.json").write_text(json.dumps(report,indent=2,allow_nan=False))
    print("CASE",json.dumps({k:out[k] for k in ("seed","initiated","target_contact","bilateral_lift_ticks",
          "transferred","placed","peak_tcp_force_n","stops","native_act_s")}),flush=True)
assert len(report["cases"])==4
