"""Paired official AMD64 participant runtime with closed-loop evaluation-only engine."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
import uuid

import modal
from infra.modal.pilot import find_pinned_archive, make_image, stage
from .export import export, HERE


def run(out, panel):
    out.mkdir(parents=True, exist_ok=False)
    name = "dex16-dispatch-runtime-" + uuid.uuid4().hex[:8]
    with TemporaryDirectory() as tmp, modal.App(name).run(environment_name="main") as app:
        root = Path(tmp)
        pack = stage(Path(os.environ["RC_ENGINE_DIR"]).parent, find_pinned_archive(), root)
        shutil.rmtree(root/"submission")
        shutil.rmtree(root/"weights")
        shutil.copytree(os.environ["RC_WEIGHTS_DIR"], root/"weights")
        base = modal.Image.from_registry(pack["v13_image"], setup_dockerfile_commands=["USER root","ENTRYPOINT []"])
        def worker(arm):
            build = root/arm
            build.mkdir()
            for part in ("pilot","requirements.txt","weights"):
                (build/part).symlink_to(root/part)
            export(build/"submission", arm)
            image = make_image(base, build).add_local_file(HERE/"runtime_probe.py", "/eval/probe.py")
            for rel in ("training/nut_perception/scenes.py", "data_pipeline/sim/engine.py"):
                image = image.add_local_file(Path(rel), "/eval/"+rel)
            image.build(app)
            env = dict(RC_PROBE_PANEL=panel, MUJOCO_GL="egl",PYOPENGL_PLATFORM="egl", NVIDIA_DRIVER_CAPABILITIES="all",
                       __EGL_VENDOR_LIBRARY_FILENAMES="/scratch/nvidia-egl.json",
                       PYTHONDONTWRITEBYTECODE="1", OPENBLAS_NUM_THREADS="1")
            sandbox = modal.Sandbox.create("/opt/venv/bin/python","-u","/eval/probe.py",
                       app=app, image=image, gpu="RTX-PRO-6000", cpu=4, memory=12288,
                       timeout=600, block_network=True, env=env)
            try:
                (out/(arm+".json")).write_text(json.dumps(dict(image=image.object_id, id=sandbox.object_id,
                                               app=app.app_id, base=pack["v13_image"], panel=panel), indent=2))
                with (out/(arm+".log")).open("w") as f:
                    for line in sandbox.stdout:
                        f.write(line)
                        f.flush()
                sandbox.wait(raise_on_termination=False)
                (out/(arm+".err")).write_text(sandbox.stderr.read())
                if sandbox.returncode:
                    raise RuntimeError(f"{arm}: exit {sandbox.returncode}")
            finally:
                sandbox.terminate()
        with ThreadPoolExecutor(3) as pool:
            list(pool.map(worker, ("shipping","previous","candidate")))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("--panel", choices=("known", "replicate"), default="known")
    run(**vars(p.parse_args()))
