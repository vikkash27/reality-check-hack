"""CPU-only Mesa software renderer and the pack's version-pinned physics dependencies."""

import modal

BASE = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("git", "zstd", "libosmesa6", "libgl1", "libglib2.0-0")
    .pip_install(
        "mujoco==4.0.1",
        "numpy==2.4.6",
        "pillow==13.0.0",
        "opencv-python-headless==4.13.0.92",
    )
    .env(
        {
            "MUJOCO_GL": "osmesa",
            "PYOPENGL_PLATFORM": "osmesa",
            "GALLIUM_DRIVER": "llvmpipe",
            "LP_NUM_THREADS": "2",
            "OMP_NUM_THREADS": "1",
            "OPENBLAS_NUM_THREADS": "1",
            "RC_SAFETY_STOP": "enforce",
            "RC_ENGINE_DIR": "/pack/engine",
            "PC_TEACHER": "/bundle/teacher",
            "RC_WEIGHTS_DIR": "/weights",
            "SCALE_STOCK_DIR": "/extern",
            "PYTHONPATH": "/src:/src/rc_sdk",
        }
    )
)
if __name__ == "__main__":
    app = modal.App("dex11-scale-osmesa-build")
    with modal.enable_output(), app.run(environment_name="main"):
        print("APP", app.app_id, flush=True)
        BASE.build(app)
        print("IMAGE", BASE.object_id, flush=True)
