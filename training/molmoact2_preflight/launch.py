"""One bounded offline RTX PRO 6000 preflight."""
import argparse,json,time,uuid
from pathlib import Path
import modal
from .constants import IMAGE,MODEL_SHA,VOLUME
p=argparse.ArgumentParser();p.add_argument('sample',type=Path);p.add_argument('output',type=Path);args=p.parse_args()
source=Path(__file__).parent;run='molmoact2-probe-'+uuid.uuid4().hex[:12];app=modal.App(run)
image=(modal.Image.from_registry(IMAGE,setup_dockerfile_commands=['USER root','ENTRYPOINT []']).add_local_file(source/'probe.py','/probe/probe.py').add_local_file(source/'constants.py','/probe/constants.py').add_local_dir(args.sample,'/inputs/sample'))
volume=modal.Volume.from_name(VOLUME,environment_name='main').read_only()
args.output.mkdir(parents=True,exist_ok=False)
with modal.enable_output(),app.run(environment_name='main'):
    start=time.monotonic()
    box=modal.Sandbox.create('python','-u','/probe/probe.py',app=app,image=image,name=run,gpu='RTX-PRO-6000',cpu=4,memory=32768,timeout=900,block_network=True,env={'HF_HUB_OFFLINE':'1','TRANSFORMERS_OFFLINE':'1'},volumes={'/weights':volume})
    record=dict(run=run,app=app.app_id,sandbox=box.object_id,image=IMAGE,model=MODEL_SHA,network_blocked=True)
    (args.output/'launch.json').write_text(json.dumps(record,indent=2)+'\n')
    try:
        with (args.output/'stdout.log').open('w') as log:
            for line in box.stdout:
                print(line,end='',flush=True);log.write(line);log.flush()
        box.wait(raise_on_termination=False)
        (args.output/'stderr.log').write_text(box.stderr.read())
        record.update(code=box.returncode,elapsed_s=time.monotonic()-start)
        (args.output/'launch.json').write_text(json.dumps(record,indent=2)+'\n')
        for name in ('result.json','action-output-update.safetensors'):
            try:
                with box.open('/scratch/probe-output/'+name,'rb') as file:(args.output/name).write_bytes(file.read())
            except Exception as exc:print('No artifact',name,str(exc),flush=True)
        if box.returncode:raise SystemExit((args.output/'stderr.log').read_text())
    finally:box.terminate()
