"""CPU-only networked staging. The inference sandbox uses a different image."""

import modal

from .constants import VOLUME


def main():
    from pathlib import Path

    source = Path(__file__).parent
    app = modal.App("rc-moondream-grounding-stage-9a7d402")
    image = (modal.Image.debian_slim(python_version="3.12")
             .pip_install("huggingface-hub==0.34.4")
             .add_local_file(source / "stage.py", "/probe/stage.py")
             .add_local_file(source / "constants.py", "/probe/constants.py"))
    volume = modal.Volume.from_name(VOLUME, environment_name="main")
    with modal.enable_output(), app.run(environment_name="main"):
        box = modal.Sandbox.create(
            "python", "-u", "/probe/stage.py", app=app, image=image, cpu=2,
            memory=4096, timeout=900, volumes={"/artifacts": volume},
        )
        print(f"{app.app_id} {box.object_id}", flush=True)
        box.wait(raise_on_termination=False)
        print(box.stdout.read(), flush=True)
        if box.returncode:
            raise SystemExit(box.stderr.read())


if __name__ == "__main__":
    main()
