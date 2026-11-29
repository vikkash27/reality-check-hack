"""Train pinned YOLO seg/pose from a frozen dataset, with epoch durability hooks.

DDP: launch this module with torchrun; every rank registers these callbacks.
Automatic Ultralytics child spawning does not preserve arbitrary Python callbacks.
"""
from __future__ import annotations
import argparse
from hashlib import sha256
import json
import math
import os
import shutil
from pathlib import Path
import time

from data_pipeline.modular_perception.capture import canonical, write_json
from .dataset import verify_snapshot

ULTRALYTICS_VERSION = "8.4.216"


def rank_zero():
    return int(os.environ.get("RANK", "-1")) in (-1, 0)


def train(dataset, output, weights, *, kind="segment", epochs=20, batch=256, imgsz=640,
          device="0", workers=None, resume=None, volume_name=None, smoke_seconds=None,
          slow_epoch_seconds=180., commit=None, initial_loss_scale=64., patience=10, require_update_proof=True, val_every=1, epoch_callback=None, image_cache="ram", gpu_memory_fraction=None):
    """Callable training API. Optional commit() runs only on rank zero every saved epoch.

    `weights` and `resume` are local .pt paths. No automatic model downloads.
    Return path to run; checkpoint1.pt etc and epoch_metrics.jsonl are durable.
    Smoke uses a two-minute time budget via trainer stop callback, then validates.
    A slow epoch writes reduce_imgsz.request.json for the coordinator to restart
    from last.pt at512; this run does not silently mutate the data/geometry.
    """
    import ultralytics
    from ultralytics import YOLO
    import torch
    if gpu_memory_fraction is not None:
        torch.cuda.set_per_process_memory_fraction(gpu_memory_fraction,0)
    if ultralytics.__version__ != ULTRALYTICS_VERSION:
        raise RuntimeError(f"Expected ultralytics{ULTRALYTICS_VERSION}, got {ultralytics.__version__}")
    if kind not in ("segment", "pose"):
        raise ValueError("kind must be segment or pose")
    dataset, output, weights = Path(dataset).resolve(), Path(output).resolve(), Path(weights).resolve()
    if not weights.is_file() or weights.suffix != ".pt":
        raise FileNotFoundError(f"Explicit local YOLO .pt weights required: {weights}")
    if resume is not None and not Path(resume).is_file():
        raise FileNotFoundError(resume)
    world = int(os.environ.get("WORLD_SIZE", "1"))
    workers = workers if workers is not None else (8 if world > 1 else 16)
    if world > 1 and workers * world > 32:
        raise ValueError("DDP dataloader workers exceed32CPU budget")
    if "," in str(device) and world == 1:
        raise ValueError("MultiGPU requires torchrun --nproc_per_node; callbacks must run on all ranks")
    if (dataset/'index.json').exists():
        from .image_index import verify_index
        snapshot_hash,snapshot=verify_index(dataset)
    else:
        snapshot_hash, snapshot = verify_snapshot(dataset)
    if not snapshot["counts"]["train"] or not snapshot["counts"]["val"]:
        raise ValueError("Train and validation partitions must be nonempty")
    metadata = dict(schema="modular-perception-training-v1", dataset_sha256=snapshot_hash,
                    training_source_sha256=sha256(Path(__file__).read_bytes()).hexdigest(),
                    kind=kind, initial_weights_sha256=sha256(weights.read_bytes()).hexdigest(),
                    ultralytics=ultralytics.__version__, torch=torch.__version__,
                    world_size=world, epochs=epochs, batch=batch, imgsz=imgsz,
                    dataset_counts=snapshot["counts"])
    if rank_zero():
        output.mkdir(parents=True, exist_ok=True)
        existing = output / "training_manifest.json"
        if existing.exists():
            previous = json.loads(existing.read_text())
            if resume is None:
                raise FileExistsError("Existing run requires explicit resume checkpoint")
            if previous["dataset_sha256"] != snapshot_hash or previous["kind"] != kind:
                raise ValueError("Resume dataset/task mismatch; freeze a separate v2 run")
        else:
            write_json(existing, metadata)
    model = YOLO(str(Path(resume).resolve()) if resume else str(weights), task=kind)
    if model.task != kind:
        raise ValueError(f"Checkpoint task {model.task} != {kind}")
    started = time.monotonic()
    epoch_started = [started]
    training_started = [None]
    epoch_gpu_peak = [0.]
    saved_epoch_times = []
    current_epoch=[0]
    last_validation_epoch=[0]
    rank = int(os.environ.get("RANK", "0"))
    proof = dict(rank=rank, local_rank=int(os.environ.get("LOCAL_RANK", "0")),
                 world_size=world, backward_observed=False, optimizer_updates=0, scaled_gradient_overflows=0)
    proof_path = output / f"rank{rank}_training_proof.json"
    volume = None
    if volume_name and rank_zero():
        import modal
        volume = modal.Volume.from_name(volume_name)

    def train_started(trainer):
        training_started[0] = time.monotonic()
        if initial_loss_scale is not None and trainer.amp:
            trainer.scaler=torch.amp.GradScaler('cuda',init_scale=initial_loss_scale,enabled=True)
        output.mkdir(parents=True, exist_ok=True)
        parameter = next(p for p in trainer.model.parameters() if p.requires_grad)
        def gradient_seen(gradient):
            if not proof["backward_observed"]:
                finite = bool(torch.isfinite(gradient).all().item())
                magnitude = float(gradient.detach().float().abs().max().item())
                if not finite:
                    # AMP GradScaler legitimately skips early overflowing scaled passes.
                    # Require a later finite backward and real update before acceptance.
                    proof["scaled_gradient_overflows"] += 1
                    return gradient
                proof.update(backward_observed=True, gradient_abs_max=magnitude)
            return gradient
        parameter.register_hook(gradient_seen)
        before_update = [None]
        def before_step(optimizer, args, kwargs):
            before_update[0] = parameter.detach().clone() if proof["optimizer_updates"] == 0 else None
        def after_step(optimizer, args, kwargs):
            before = before_update[0]
            if before is not None:
                delta = float((parameter.detach() - before).float().abs().max().item())
                loss = float(trainer.loss.detach().item())
                if not math.isfinite(loss) or not math.isfinite(delta):
                    raise RuntimeError(f"Nonfinite update on rank {rank}")
                if delta > 0 and proof["backward_observed"]:
                    proof.update(optimizer_updates=1, parameter_delta_abs_max=delta,
                                 loss=loss, device=str(trainer.device),
                                 gpu=torch.cuda.get_device_name(trainer.device),
                                 elapsed_seconds=time.monotonic() - started)
                    write_json(proof_path, proof)
        trainer.optimizer.register_step_pre_hook(before_step)
        trainer.optimizer.register_step_post_hook(after_step)
        # Assert the pinned trainer kept explicit resume overrides.
        if int(trainer.args.imgsz) != imgsz or (batch >= 1 and int(trainer.args.batch) != batch):
            raise RuntimeError("Trainer silently reset requested imgsz/batch on resume")
        if Path(trainer.args.data).resolve() != dataset / kind / "data.yaml":
            raise RuntimeError("Resume changed frozen dataset")

    def epoch_begin(trainer):
        current_epoch[0]=int(trainer.epoch)+1
        epoch_started[0] = time.monotonic()
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats(trainer.device)

    def epoch_end(trainer):
        trainer.args.val=((int(trainer.epoch)+1)%val_every==0 or int(trainer.epoch)+1>=epochs)
        peak = torch.cuda.max_memory_allocated(trainer.device) / 2**30 if torch.cuda.is_available() else 0.
        if torch.distributed.is_available() and torch.distributed.is_initialized():
            value = torch.tensor(peak, device=trainer.device)
            torch.distributed.all_reduce(value, op=torch.distributed.ReduceOp.MAX)
            peak = float(value.item())
        epoch_gpu_peak[0] = peak

    def batch_end(trainer):
        if smoke_seconds and training_started[0] is not None and time.monotonic() - training_started[0] >= smoke_seconds:
            trainer.stop = True

    def model_saved(trainer):
        if not rank_zero():
            return
        elapsed = time.monotonic() - epoch_started[0]
        saved_epoch_times.append(elapsed)
        invalid_metrics = {key: str(value) for key, value in trainer.metrics.items()
                           if not math.isfinite(float(value))}
        metrics = {key: (float(value) if key not in invalid_metrics else None)
                   for key, value in trainer.metrics.items()}
        row = dict(epoch=int(trainer.epoch) + 1, epoch_seconds=elapsed,
                   eta_seconds=sum(saved_epoch_times) / len(saved_epoch_times) * max(0, epochs - int(trainer.epoch) - 1),
                   peak_gpu_allocated_gib=epoch_gpu_peak[0], global_batch=int(trainer.args.batch),
                   per_rank_batch=int(trainer.args.batch) // world, world_size=world,
                   imgsz=int(trainer.args.imgsz), workers_per_rank=workers,
                   elapsed_seconds=time.monotonic() - started, metrics=metrics,
                   nonfinite_metrics=invalid_metrics,
                   last=str(trainer.last), dataset_sha256=snapshot_hash)
        if smoke_seconds:
            row["eta_seconds"] = max(0., smoke_seconds - (time.monotonic() - training_started[0]))
        row['validation_ran']=last_validation_epoch[0]==int(trainer.epoch)+1
        row['validation_epoch']=last_validation_epoch[0] or None
        row['training_losses']={key:float(value) for key,value in trainer.tloss.items()}
        row['workers_per_rank']=int(trainer.train_loader.num_workers)
        if not last_validation_epoch[0]:row['metrics']={}
        # Callback is after save_model; do not expose a checksum of an in-progress save.
        if Path(trainer.last).is_file():
            row["checkpoint_sha256"] = sha256(Path(trainer.last).read_bytes()).hexdigest()
        with (output / "epoch_metrics.jsonl").open("ab") as stream:
            stream.write(canonical(row) + b"\n")
            stream.flush()
            os.fsync(stream.fileno())
        temporary_metrics = output / "metrics.json.partial"
        write_json(temporary_metrics, row)
        temporary_metrics.replace(output / "metrics.json")
        if kind == "segment" and imgsz > 512 and elapsed > slow_epoch_seconds and not smoke_seconds:
            # final_eval strips optimiser from last.pt; retain a resumable copy.
            checkpoint = output / "weights" / "resume512.pt"
            shutil.copyfile(trainer.last, checkpoint)
            write_json(output / "reduce_imgsz.request.json", dict(epoch=row["epoch"],
                       epoch_seconds=elapsed, requested_imgsz=512, resume=str(checkpoint)))
            trainer.stop = True  # trainer broadcasts rank0 stop after epoch callbacks
        # Freeze an optimiser-bearing checkpoint before final_eval can strip last.pt.
        resumable = output / "weights" / "resume.pt"
        shutil.copyfile(trainer.last, resumable)
        if commit:
            commit()
        if volume:
            volume.commit()
        if epoch_callback:
            epoch_callback(row)

    model.add_callback("on_val_start",lambda validator:last_validation_epoch.__setitem__(0,current_epoch[0]))
    model.add_callback("on_train_start", train_started)
    model.add_callback("on_train_epoch_start", epoch_begin)
    model.add_callback("on_train_epoch_end", epoch_end)
    model.add_callback("on_train_batch_end", batch_end)
    model.add_callback("on_model_save", model_saved)
    # Fixture landmarks have fixed semantic left/right order. Reflections would
    # require a proven landmark permutation; disable both flips for pose.
    model.train(data=str(dataset / kind / "data.yaml"), epochs=epochs, imgsz=imgsz,
                batch=batch, device=device, workers=workers, project=str(output.parent),
                name=output.name, exist_ok=True, resume=bool(resume), save=True,
                save_period=1, val=True, plots=False, seed=2711, cos_lr=True, cache=image_cache, amp=True,
                time=smoke_seconds / 3600 if smoke_seconds else None,
                close_mosaic=5, fliplr=0. if kind == "pose" else .5,
                flipud=0., degrees=0., deterministic=True, patience=patience)
    if rank_zero():
        missing = [i for i in range(world) if not (output / f"rank{i}_training_proof.json").is_file()]
        if missing and require_update_proof:
            raise RuntimeError(f"No actual forward/backward/update evidence for ranks {missing}")
        write_json(output / "completed.json", dict(dataset_sha256=snapshot_hash,
                   elapsed_seconds=time.monotonic() - started,
                   smoke=bool(smoke_seconds), last=str(output / "weights" / "last.pt")))
        if commit:
            commit()
        if volume:
            volume.commit()
    return str(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--weights", required=True, type=Path)
    parser.add_argument("--kind", choices=("segment", "pose"), default="segment")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch", type=int, default=256)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--device", default="0")
    parser.add_argument("--workers", type=int)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--volume-name")
    parser.add_argument("--smoke-seconds", type=float)
    parser.add_argument("--slow-epoch-seconds", type=float, default=180.)
    args = parser.parse_args()
    train(**vars(args))


if __name__ == "__main__":
    main()
