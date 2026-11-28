"""Prepare an audited, washer-excluded expanded corpus on the team volume."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import uuid

import modal

from launch_compact import IMAGE, VOLUME


def main():
    p = argparse.ArgumentParser()
    p.add_argument('sources', type=Path)
    p.add_argument('output', type=Path)
    p.add_argument('--baseline-membership', required=True)
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    script = Path(__file__).with_name('expanded_data.py')
    volume = modal.Volume.from_name(VOLUME, environment_name='main')
    name = 'pure-expanded-data-' + uuid.uuid4().hex[:12]
    remote = 'runs/' + name + '/data'
    image = modal.Image.from_registry(IMAGE, setup_dockerfile_commands=['USER root', 'ENTRYPOINT []'])
    image = image.add_local_file(script, '/team/expanded_data.py')
    # This file contains team-volume paths, hashes and target eligibility metadata.
    image = image.add_local_file(args.sources, '/team/sources.json')
    app = modal.App(name)
    with modal.enable_output(), app.run(environment_name='main'):
        box = modal.Sandbox.create('/opt/venv/bin/python', '-u', '/team/expanded_data.py',
                '--volume', '/data', '--sources', '/team/sources.json',
                '--baseline-membership', '/data/'+args.baseline_membership,
                '--output', '/data/'+remote, app=app, image=image, volumes={'/data':volume},
                cpu=6, memory=16384, timeout=1800, block_network=True)
        receipt = dict(app=app.app_id, sandbox=box.object_id, output=remote, volume=VOLUME,
                       sources_sha256=sha256(args.sources.read_bytes()).hexdigest(),
                       adapter_sha256=sha256(script.read_bytes()).hexdigest())
        (args.output/'launch.json').write_text(json.dumps(receipt,indent=2)+'\n')
        print(json.dumps(receipt),flush=True)
        for line in box.stdout:
            print(line,end='',flush=True)
        box.wait(raise_on_termination=False)
        if box.returncode:
            raise RuntimeError(box.stderr.read())
        data = b''.join(volume.read_file(remote+'/manifest.json'))
        (args.output/'manifest.json').write_bytes(data)
        receipt['manifest_sha256'] = sha256(data).hexdigest()
        (args.output/'launch.json').write_text(json.dumps(receipt,indent=2)+'\n')
        print(json.dumps(receipt),flush=True)


if __name__ == '__main__':
    main()
