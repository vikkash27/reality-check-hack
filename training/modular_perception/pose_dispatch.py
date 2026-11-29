"""Single durable dependency dispatch for the isolated support-pose fine-tune app."""
import json
import time
from hashlib import sha256
from pathlib import Path
import modal

def execute_gpu(config,model_volume,hardware):
    from training.modular_perception.pose_finetune import run, validate_config
    validate_config(config)
    registry=modal.Dict.from_name('rc-support-pose-v1-dispatch',create_if_missing=True)
    key=config['job_id']+':gpu'
    if not registry.put(key,dict(state='RUNNING',config=config,at=time.time()),skip_if_exists=True):
        raise RuntimeError('GPU lease already claimed; manual exact-checkpoint recovery only')
    result=run(config,commit=model_volume.commit,hardware=hardware)
    registry.put(key,dict(state='COMPLETE',result=result,at=time.time()))
    return result


def dispatch(config,model_volume,support):
    from training.modular_perception.pose_finetune import read_pinned_checkpoint, validate_config
    validate_config(config)
    if config.get('resource_admission') != 'NEXT_FREE_GPU_POSE_BEFORE_ACT':
        raise ValueError('Resource owner must admit the dependency-gated H100 slot')
    registry=modal.Dict.from_name('rc-support-pose-v1-dispatch',create_if_missing=True)
    key=config['job_id']+':dispatch'
    if not registry.put(key,dict(state='WAITING_LABELS',config=config,at=time.time()),skip_if_exists=True):
        return registry.get(key)
    deadline=config['deadline_unix']
    def wait(call_id):
        remaining=deadline-time.time()
        if remaining<=0:raise TimeoutError('Dispatch deadline passed; no GPU requested')
        return modal.FunctionCall.from_id(call_id).get(timeout=remaining)
    preflight = wait(config['preflight_call_id'])
    if (
        preflight.get('status') != 'PASS'
        or preflight.get('device') != 'cpu'
        or preflight.get('job_id') != config['job_id']
        or preflight.get('checkpoint_pin') != config['checkpoint_pin']
        or preflight.get('release_sha256') != config['release_sha256']
    ):
        raise RuntimeError('Corrected image CPU preflight and pinned dispatch inputs disagree')
    release=wait(config['producer_call_id'])
    if release.get('status') != 'APPROVED' or release.get('images') != {'train':3600,'val':1200}:
        raise RuntimeError('Expected full4800-frame APPROVED expansion; do not reinterpret a partial dataset')
    support.reload()
    release_path=Path(config['release_path'])
    raw=release_path.read_bytes()
    if json.loads(raw)!=release:raise RuntimeError('Producer result and immutable release disagree')
    if sha256(raw).hexdigest()!=config['release_sha256']:
        raise RuntimeError('Final release does not match independently validated pin')
    validate_config(config)
    registry.put(key,dict(state='WAITING_NEXT_FREE_GPU_POSE_PRIORITY',config=config,at=time.time()))
    remaining=deadline-time.time()
    if remaining<=0:raise TimeoutError('Deadline passed before resource admission')
    admission=modal.Queue.from_name(config['admission_queue_name'],create_if_missing=True).get(timeout=remaining)
    if admission.get('job_id')!=config['job_id'] or admission.get('owner')!=config['admission_owner'] or admission.get('pose_before_act') is not True or not admission.get('free_gpu_slot_id') or not admission.get('lease_id') or not 0 < admission.get('projected_global_usd',float('inf')) <= 1200:
        raise RuntimeError('Resource admission must grant first-free pose priority, a real free slot, exclusive lease and global1200 cap')
    registry.put(config['job_id']+':admission',admission)
    if time.time()>=deadline:raise TimeoutError('No GPU requested after dispatch deadline')
    model_volume.reload()
    predecessor=read_pinned_checkpoint(config)
    # Atomic launch claim. Failed/crashed dispatch never auto-retries a GPU spawn.
    if not registry.put(config['job_id']+':spawn',dict(state='CLAIMED',at=time.time()),skip_if_exists=True):
        return registry.get(key)
    call=modal.Function.from_name('rc-support-pose-finetune-v1','train_support_pose_v1').spawn(config)
    receipt=dict(state='DISPATCHED',gpu_call_id=call.object_id,config=config,
                 predecessor_at_dispatch=predecessor,at=time.time())
    registry.put(key,receipt)
    output=Path('/models/dispatches')/config['job_id'];output.mkdir(parents=True,exist_ok=True)
    (output/'dispatch.json').write_text(json.dumps(receipt,indent=2)+'\n');model_volume.commit()
    print(json.dumps(receipt),flush=True)
    return receipt
