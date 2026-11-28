"""Single native model process, with separate current-pack engine subprocesses."""
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from training.fastener_phase.policy import FastenerPolicy
from training.modal_pilot import PINNED_FLUX_BASE_SHA

DIR = Path(__file__).resolve().parent


def main(out):
    src = Path("/flux/runs/fastener-phase-ace7ebde2ec9")
    snapshot = Path("/scratch/weights-grasp")
    snapshot.mkdir()
    for name in ["recipe.json", "head.safetensors"]:
        (snapshot / name).symlink_to(src / name)
    (snapshot / PINNED_FLUX_BASE_SHA).symlink_to(Path("/flux/models") / PINNED_FLUX_BASE_SHA)
    spec = json.loads((DIR / "protocol.json").read_text())
    if json.loads((snapshot / "recipe.json").read_text())["head_sha256"] != spec["overlay_sha256"]:
        raise ValueError("Wrong overlay")
    os.environ["RC_WEIGHTS_DIR"] = str(snapshot)
    model = FastenerPolicy()
    started = time.monotonic()
    model.load()
    print(json.dumps({"loaded_s": time.monotonic() - started}), flush=True)
    Path("/scratch/nvidia-egl.json").write_text(
        '{"file_format_version":"1.0.0","ICD":{"library_path":"libEGL_nvidia.so.0"}}')
    pairs = [(s, mode) for s in spec["holdout"] for mode in ("flux_guard", "flux", "classical_kit", "classical88")]
    pairs.extend((s, "flux_guard") for s in spec["diagnostic"])
    for seed, mode in pairs:
        print(json.dumps({"starting": [seed, mode]}), flush=True)
        export = "/rc88" if mode == "classical88" else "/kit"
        env = dict(os.environ, GRASP_PACK="/current", RC_WEIGHTS_DIR="/calibration",
                   PYTHONPATH=f"{export}:/team:/current/engine:/opt/engine-deps",
                   MUJOCO_GL="egl", PYOPENGL_PLATFORM="egl",
                   __EGL_VENDOR_LIBRARY_FILENAMES="/scratch/nvidia-egl.json")
        cmd = [sys.executable, "-u", str(DIR / "rollout.py"), mode, str(seed), str(out)]
        with subprocess.Popen(cmd, env=env, text=True, stdin=subprocess.PIPE, stdout=subprocess.PIPE) as proc:
            result = None
            for line in proc.stdout:
                if not line.startswith("{"):
                    continue
                data = json.loads(line)
                if "obs" in data:
                    proc.stdin.write(json.dumps(model.act(data["obs"])) + "\n")
                    proc.stdin.flush()
                elif "result" in data:
                    result = data
                    print(json.dumps(result), flush=True)
            if proc.wait() or result is None:
                raise RuntimeError(f"Native engine failed in {mode}/{seed}")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
