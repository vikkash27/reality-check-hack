"""Bounded, deployed evaluation of exported .pt pairs against their own certificate."""
from pathlib import Path
import json
import sys
import tempfile
import modal

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "rc-modal"))
from rc_training import gpu_image, volume

app = modal.App("rc-perception-heldout-stage1")
image = gpu_image.add_local_file(ROOT / "rc-modal/rc_training.py", "/app/rc_training.py").add_local_file(ROOT / "evaluation/v0_stage_eval.py", "/app/v0_stage_eval.py")


@app.function(image=image, gpu="L4", cpu=(8,8), memory=(16384,16384), volumes={"/data":volume},
              timeout=1200, startup_timeout=300, max_containers=1, retries=0, scaledown_window=2)
def heldout(job: str, dataset: str, segment_descriptor: str, pose_descriptor: str):
    from v0_stage_eval import evaluate
    import re
    allowed = ("/data/datasets/", "/data/exports/perception/", "/data/exports/perception/")
    for item, prefix in zip((dataset,segment_descriptor,pose_descriptor), allowed, strict=True):
        if not item.startswith(prefix) or ".." in Path(item).parts:
            raise ValueError("Unexpected artifact namespace")
    if not re.fullmatch("v0-[a-z0-9-]{1,70}",job):
        raise ValueError("Invalid job ID")
    folder = Path("/data/evaluation/perception") / job
    folder.mkdir(parents=True, exist_ok=False)
    (folder/"inputs.json").write_text(json.dumps(dict(dataset=dataset,segment=segment_descriptor,pose=pose_descriptor)))
    volume.commit()
    with tempfile.TemporaryDirectory() as work:
        result = evaluate(dataset, segment_descriptor, pose_descriptor, work)
    (folder/"metrics.json").write_text(json.dumps(result, allow_nan=False, indent=2))
    volume.commit()
    return str(folder/"metrics.json")
