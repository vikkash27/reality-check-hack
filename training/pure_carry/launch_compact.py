"""Run the paired compact repair against the staged team corpus on one B200."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import uuid

import modal

IMAGE = 'ghcr.io/lucasucal/rc-policy@sha256:35798e9e7beb1bad67e375b3b8b6ad4173672dd4bd72c33e182bfba9ea3850f4'
VOLUME = 'reality-check-flux3-pilot'
ORIGINAL = 'runs/pure-vla-346f02e587'


def main():
    p = argparse.ArgumentParser()
    p.add_argument('model_code', type=Path)
    p.add_argument('spatial_dir')
    p.add_argument('out', type=Path)
    args = p.parse_args()
    script = Path(__file__).with_name('compact.py')
    args.out.mkdir(parents=True, exist_ok=False)
    volume = modal.Volume.from_name(VOLUME, environment_name='main')
    # Verify the hosted staging transaction finished before requesting a GPU.
    raw = b''.join(volume.read_file(args.spatial_dir + '/manifest.json'))
    manifest = json.loads(raw)
    assert manifest['train_parents'] == 300 and manifest['validation_parents'] == 12
    image = modal.Image.from_registry(IMAGE, setup_dockerfile_commands=['USER root','ENTRYPOINT []'])
    image = image.add_local_file(args.model_code, '/team/training/pure_vla/model.py')
    image = image.add_local_file(script, '/team/compact.py')
    name = 'pure-terminal-' + uuid.uuid4().hex[:12]
    remote = 'runs/' + name
    app = modal.App(name)
    with modal.enable_output(), app.run(environment_name='main'):
        box = modal.Sandbox.create('/opt/venv/bin/python', '-u', '/team/compact.py',
                '/data/'+args.spatial_dir, '/data/'+ORIGINAL+'/input',
                '/data/'+ORIGINAL+'/trained/model.pt', '/data/'+remote,
                app=app, image=image, cpu=4, memory=16384, gpu='B200', timeout=1200, block_network=True,
                volumes={'/data':volume}, env={'PYTHONPATH':'/team','PYTHONDONTWRITEBYTECODE':'1'})
        receipt = dict(app=app.app_id, sandbox=box.object_id, remote=remote, image=IMAGE, volume=VOLUME,
                       gpu_request='B200', spatial_manifest_sha256=sha256(raw).hexdigest(),
                       trainer_sha256=sha256(script.read_bytes()).hexdigest(), model_sha256=sha256(args.model_code.read_bytes()).hexdigest())
        (args.out/'launch.json').write_text(json.dumps(receipt,indent=2)+'\n')
        print(json.dumps(receipt), flush=True)
        for line in box.stdout:
            print(line,end='',flush=True)
        box.wait(raise_on_termination=False)
        if box.returncode:
            raise RuntimeError(box.stderr.read())
        for f in ('control/model.pt', 'corrected/model.pt', 'report.json'):
            local = args.out/f
            local.parent.mkdir(exist_ok=True)
            local.write_bytes(b''.join(volume.read_file(remote+'/'+f)))


if __name__ == '__main__':
    main()
