import json
from pathlib import Path
import time
import modal
from .constants import VOLUME

source = Path(__file__).parent
app = modal.App("molmoact2-stage-e432d85")
image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("huggingface-hub==0.34.4")
    .add_local_file(source / "stage.py", "/probe/stage.py")
    .add_local_file(source / "constants.py", "/probe/constants.py")
)
volume = modal.Volume.from_name(VOLUME, environment_name="main")
out = Path(".local/molmoact2/stage-v2")
out.mkdir(parents=True, exist_ok=False)
with modal.enable_output(), app.run(environment_name="main"):
    started = time.monotonic()
    box = modal.Sandbox.create(
        "python",
        "-u",
        "/probe/stage.py",
        app=app,
        image=image,
        cpu=4,
        memory=8192,
        timeout=900,
        volumes={"/artifacts": volume},
    )
    (out / "launch.json").write_text(
        json.dumps(dict(app=app.app_id, sandbox=box.object_id))
    )
    with (out / "stdout.log").open("w") as log:
        for line in box.stdout:
            print(line, end="", flush=True)
            log.write(line)
            log.flush()
    box.wait(raise_on_termination=False)
    (out / "stderr.log").write_text(box.stderr.read())
    (out / "exit.json").write_text(
        json.dumps(dict(code=box.returncode, elapsed_s=time.monotonic() - started))
    )
    if box.returncode:
        raise SystemExit((out / "stderr.log").read_text())
