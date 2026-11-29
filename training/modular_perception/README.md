# ML-MOD-01 perception datasets and training

Owned files only: `data_pipeline/modular_perception/`, `training/modular_perception/`.
Input code: f9b931e. Engine: participant pack60b22acaa2deda6b93b18d8af04e178f62a7c561.
No model training, weight download, official submission or large dataset generation is implied by these files.

## Render and validate

Install the organiser engine in the render environment, or put its `engine/` on
PYTHONPATH. MuJoCo4.0.1, NumPy, Pillow and OpenCV are required. Modal CPU image
must include `opencv-python-headless`; no network is used by the writer.

```sh
python -m data_pipeline.modular_perception --task bolt_to_tray --seeds 0:4 \
  --profile public --packdir /app/packs-ours --split train --output /data/shards/smoke
python -m data_pipeline.modular_perception.validate /data/shards/smoke /data/audits/smoke
```

Callable: `render_shard(task, seeds, profile, packdir, output, *, split=None,
heldout_rooms=("office",), room=None)`. Task is a builtin ID, pack task ID,
task JSON path or a task dictionary. The pack directory also supplies the custom
eval profile. Missing eval profiles fail; there is no public-profile substitution.
Shard completion is atomic, output paths immutable. A retry should verify and
reuse an already completed manifest; otherwise select a fresh shard path. Partial
failed output is removed. A stale lock after process death needs investigation
before deletion.

Each parent produces6frames: current/goal × wrist/left/right. Current uses
`env.data`; goal uses the organiser's settled `_goal_data`, including its parked
arm and wrist camera. There are13part classes plus fixture class13. Masks aggregate
all fixture descendant geoms, including body and lettering; exact uint16 raster
instance labels are retained independently of YOLO's polygon approximation.
Per-role simulation timestamps, body poses, calibrated camera transforms, parent
IDs, active clutter, task JSON, variation draws and file hashes are saved.

The14fixture landmarks are block-top4corners, bores sorted by ID, pockets sorted
by ID, then tray4inner-aperture corners at wall-top height. Local/world coordinates
and pixel projections are saved. Visibility is0outside/behind,1occluded,
2visible, using rendered depth with3mm tolerance. Bore/pocket centres are virtual
points at their mouth plane; a farther background is clear. The local MacGL
renderer warned that depth precision is limited; repeat visibility checks in the
Modal software renderer before broad generation.

Office is held out into validation even with `split='train'`. Seed900000:900200
is always test. Other parents use explicit split, or a deterministic80/10/10
hash. Split all views/goals/augmentations by parent. Dispatch held combinations
with explicit `split='val'`/`'test'`; do not train them. Training-only profiles
should exclude office. Snapshot assembly rejects a parent's cross-split reuse.
No training code receives raw masks/geometry unless explicitly requested by its
training task; runtime inference must consume contestant RGB/proprio only.

## Freeze the first tranche, then train

```sh
python -m training.modular_perception --output /data/datasets/v1 /data/shards/SHARD_A /data/shards/SHARD_B
# Data assembly requires nonempty train AND val. It verifies every source hash.
# New completed shards go into a separate v2 snapshot, never into a running v1.
```

Offline base weights must already exist locally. Runtime pin: Ultralytics8.4.216;
actual GPU training is an integration acceptance check. Segmentation4GPU launch:

```sh
torchrun --standalone --nproc_per_node=4 -m training.modular_perception.train \
  --dataset /data/datasets/v1 --output /data/runs/seg_v1 --weights /data/weights/yolo11s-seg.pt \
  --kind segment --epochs 20 --batch 256 --imgsz 640 --device 0,1,2,3 --workers 8 --volume-name rc-data
```

Pose singleGPU: same module, `--kind pose --epochs 30 --batch 64 --device 0
--workers 16`, with explicit local pose weights and its own output path. Both use
AMP and RAM cache. Run a separate `--smoke-seconds 120` job first; Ultralytics'
native time budget stops training with DDP synchronization, followed by checkpoint
and validation cleanup. Setup/cache and final validation add wall time. The
smoke output is separate from the full run.

Rank0 saves `metrics.json` atomically and appends `epoch_metrics.jsonl` each saved
epoch: metrics, ETA, global/per-rank batch, maximum allocated GPU memory across
ranks, elapsed time and checkpoint hash. `save_period=1` retains epoch checkpoints;
rank0 commits the Modal volume each epoch. The callback uses collectives at the
all-rank epoch-end hook, so use external torchrun rather than Ultralytics'
automatic subprocess launcher, which loses arbitrary callbacks.

If a640segmentation epoch exceeds180s, the callback saves an optimiser-bearing
`weights/resume512.pt`, writes `reduce_imgsz.request.json` and requests a synced
stop. The coordinator restarts the same command with `--resume PATH --imgsz 512`
after the first torchrun exits. Startup asserts the requested img size, batch and
frozen data path survived resume; mismatches fail. A completed `last.pt` may have
its optimiser stripped by Ultralytics; use the saved resumable epoch checkpoint.

## Comparison route after the smoke

The existing learned detector and its narrow physical result remain the control.
Keep its exact checkpoint/filter and the same executor. Compare all3proposal
sources on the same untouched RGB panel: existing detector, newYOLO, classical
baseline. Score one-to-one class-aware target recall, false proposals/image,
per-class maskIoU, keypoint error and visible/occluded subsets; include office
and held part-seat combinations separately. Set confidence thresholds on val
only. Then run paired closed-loop cases with identical seeds and executor,
recording completion, wrong-object moves, protective stops and full act time.
Promotion requires a measured paired gain; segmentation loss alone is insufficient.
The existing reproduction path is `training.fastener_detector.score` and
`training.fastener_detector.terminal` on branch `learning/fastener-detector`.
Do not silently replace the learned control or claim a40kimage dataset exists.


## B production-only Modal launch

`rc-modal/rc_training.py` owns GPU/snapshot launch independently of the CPU render orchestrator. Launch `--stage prepare` to build pinned torch2.9.1/cu128,torchvision0.24.1,Ultralytics8.4.216 and official pretrained assets onCPU. NoGPU result follows from this preflight. B records actual assets hashes in the durable runtime report.

A publishes `modular-production-approval-v1` only for its newly corrected production run; see laneB CONTEXT.md for the exact interface. `--stage freeze --approval /data/frames/RUN/production_approval.json --dataset /data/datasets/RUN-first10k` independently verifies all selected manifests, file hashes, masks/projections, writer revision and office holdout. Approval order selects whole completed shards until >=10k images and nonemptytrain/val; later shards cannot append to this snapshot. This deliberately excludes every oldpilot.

Every launch needs `--job-id UNIQUE --deadline-utc ISO_WITH_OFFSET`. Local `.local/mod-training-b/budget.json` reserves worst-case timeout +900s startup +120s drain,25% overhead and25USD build/storage allowance against B350USD envelope. Noautomatic retries; retries require a uniquejobID/reservation. Reservation remains charged pessimistically when jobsfinish, so measured savings cannot accidentally expand the envelope. CPU/RAM limits are explicit. Pricing source: https://modal.com/pricing,2026-11-29.

For eachkind, run detached `--stage smoke --kind segment|pose --dataset DATASET`, then `--stage train --kind KIND --dataset DATASET --smoke-output /data/training/SMOKE_JOB_ID`. Fulltrain fails unless the same snapshot's real120s smoke produced finiteforward/backward and nonzerooptimizer parameter update on everyrank, plus saved metrics and checkpoint. Segment uses torchrun4,H100:4,globalbatch256,workers4/rank,16CPUs/128GiB. Pose uses direct Python,H100,globalbatch64,16CPUs/64GiB; singleGPU is not launched through torchrun because Ultralytics does not initialise a1-rank processgroup.

Bothsmokes have900s outertimeout for cache/setup/finalvalidation, while actualtrain time budget is120s. Fulljobs have5400s bound. Segmentation automatically resumes the optimizer-bearing checkpoint at512px after a>180s epoch, within the sameoriginal timeout/costreservation. Everyepoch retains resumable `weights/resume.pt`, immutable epochcheckpoints, hashes, metrics, per-rankproofs andVolumecommit. Reportclass-aware validation separately from pairedclosed-loop harnessscores.


Latest user adjustment: corrected pilotd may run runtime smokes immediately. Exact sourceallowlist and manifestdigest are pinned in `certify.freeze_smoke_pilot`; only `/data/datasets/pilotd-smoke-only-{segment,pose}` is accepted. These snapshots contain108train/42val, neverreceive productioncertificates and nevermix into production. Launch `--stage smoke --dataset /data/datasets/pilotd-smoke-only-segment --kind segment` (poseanalogous). Smoke batch64segment/32pose avoids emptybatches on150images; epochcycling supplies120sactualtrain budget without duplicatingimagefiles. Fulljobs remain batch256segment/64pose,20/30epochs on approvedproduction>=10k. The latest explicitpilot exception supersedes the same-snapshot smoke requirement above; implementation/sourceidentity and actualrankupdate evidence remainrequired.

Latest allocation: originalB350USD is split into285USD cumulative for this v1 lane (including prior attempts/reservations) and65USD for the dedicated v0 chat. The local guard is now285USD. Shared200-production-image/one-epoch smoke evidence is owned by the dedicated v0 chat; coordinate compatible real rank/source proof without relabelling pilot records as production.
