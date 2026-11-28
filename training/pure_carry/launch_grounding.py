"""Stage training-only jaw-relative labels on the resident original and expanded data."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import uuid

import modal

from launch_compact import IMAGE, VOLUME

PACK = '60b22acaa2deda6b93b18d8af04e178f62a7c561'
ORIGINAL = 'runs/pure-spatial-24395d6b7fef/data'
MEMBERSHIP = 'runs/pure-washer-holdout-ffdfbfd83f5d/membership/membership.json'
EXPANDED = 'runs/pure-expanded-data-a11a6b3cd0b7/data'


def main():
    p = argparse.ArgumentParser()
    p.add_argument('pack', type=Path)
    p.add_argument('sources', type=Path)
    p.add_argument('out', type=Path)
    p.add_argument('--expanded-only', action='store_true')
    args = p.parse_args()
    assert (args.pack/'PUBLISHED_FROM').read_text().strip() == PACK
    code = Path(__file__).with_name('grounding_labels.py')
    args.out.mkdir(parents=True, exist_ok=False)
    run = 'pure-grounding-labels-' + uuid.uuid4().hex[:12]
    path = 'runs/'+run+'/labels'
    image = modal.Image.from_registry(IMAGE, setup_dockerfile_commands=['USER root', 'ENTRYPOINT []'])
    image = image.add_local_dir(args.pack/'engine', '/engine', ignore=['**/__pycache__', '**/.venv'])
    image = image.add_local_file(code, '/team/grounding_labels.py')
    image = image.add_local_file(args.pack/'PUBLISHED_FROM', '/pack/PUBLISHED_FROM')
    image = image.add_local_file(args.sources, '/team/expanded.json')
    volume = modal.Volume.from_name(VOLUME, environment_name='main')
    app = modal.App(run)
    with modal.enable_output(), app.run(environment_name='main'):
        command = ['/opt/venv/bin/python','-u','/team/grounding_labels.py',
                   '--volume','/data','--membership','/data/'+MEMBERSHIP,'--prepared','/data/'+ORIGINAL,
                   '--pack','/pack','--output','/data/'+path]
        if args.expanded_only:
            command.extend(['--expanded','/data/'+EXPANDED,'--expanded-sources','/team/expanded.json','--expanded-only'])
        box = modal.Sandbox.create(*command,
                 app=app,image=image,volumes={'/data':volume},cpu=8,memory=16384,timeout=1800,
                 block_network=True,env={'PYTHONPATH':'/engine:/team','MUJOCO_GL':'egl','NVIDIA_DRIVER_CAPABILITIES':'all','RC_SAFETY_STOP':'enforce'})
        receipt = dict(app=app.app_id, sandbox=box.object_id, volume=VOLUME, path=path, original=ORIGINAL,
                       membership=MEMBERSHIP, expanded=EXPANDED, generator_sha256=sha256(code.read_bytes()).hexdigest(),
                       pack=PACK, device='CPU')
        (args.out/'launch.json').write_text(json.dumps(receipt,indent=2)+'\n')
        print(json.dumps(receipt),flush=True)
        for line in box.stdout:
            print(line,end='',flush=True)
        box.wait(raise_on_termination=False)
        if box.returncode:
            raise RuntimeError(box.stderr.read())
        manifest = b''.join(volume.read_file(path+'/manifest.json'))
        (args.out/'manifest.json').write_bytes(manifest)
        receipt['manifest_sha256'] = sha256(manifest).hexdigest()
        (args.out/'launch.json').write_text(json.dumps(receipt,indent=2)+'\n')
        print(json.dumps(receipt),flush=True)


if __name__ == '__main__':
    main()
