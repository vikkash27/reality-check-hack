Task ID: ML-MOD-01
Human owner: Teammate 2 (learning), Vikkash (integration)
Agent / provider: Codex perception_v2
Lane: CORE
Status: VERIFY — labels and snapshots verified; pinned GPU training remains to test.
Input code revision: f9b931eecc4407231d894b8780c8025e2bca1522
Owned paths: data_pipeline/modular_perception/ and training/modular_perception/
Output patch: /private/tmp/rc-perception-v2/ with matching repository-relative paths.
No commit, push or submission performed. Worktree writes were sandbox denied;
parent integration owner copied the temporary shadow source.

What changed:
The immutable render_shard API produces six current/goal camera frames per
parent. Exact uint16 instance masks cover 13 part classes plus fixture, including
fixture lettering. Fourteen fixture landmarks retain local/world/projected
coordinates and rendered-depth visibility. Records include timestamps, camera
calibration, active clutter, settled goal state, task JSON, variation draws,
engine/source/asset provenance and file hashes. YOLO segmentation and pose
exports accompany the authoritative masks; polygons cannot represent holes.

Office is held out for validation. Seeds 900000–900199 are always test. Explicit
splits or parent hashes assign other scenes; every view/goal/profile sibling
must share its parent's split. Frozen snapshot assembly rejects duplicate frames,
parent leakage and file mutation.

The training module accepts local weights only and checks Ultralytics 8.4.216.
External torchrun retains callbacks across ranks. RAM cache, AMP, per-epoch
checkpointing, rank-zero atomic metrics.json/JSONL, ETA, distributed peak GPU
allocation and epoch volume commits are configured. Smoke uses the native
120-second training budget; setup/cache and final validation add wall time.
A slow 640-pixel epoch saves an optimiser-bearing resume512.pt and requests a
synchronized stop. The coordinator restarts torchrun with --resume and --imgsz 512.
Startup asserts that the requested size, batch and frozen dataset survived resume.

Verification commands (ENGINEPYTHON is the organiser engine environment):

PYTHONPATH=/private/tmp/rc-perception-v2:<PACK>/engine:<CACHEDCV2> ENGINEPYTHON \
  -m data_pipeline.modular_perception --task bolt_to_tray --seeds 0:4 \
  --profile public --packdir /private/tmp/rc-modal-user-v2/rc-modal/packs-ours \
  --output /private/tmp/rc-perception-smoke24-v4 --split train
python -m data_pipeline.modular_perception.validate RAW AUDIT
python -m training.modular_perception --output SNAPSHOT RAW
python -m unittest training.modular_perception.test_labels -v

Observed results:
- Four parents, 24 RGB frames rendered in 2.429989 seconds with MuJoCo 4.0.1.
- All 124 source file hashes and 98 snapshot file hashes verified.
- Training: 18 images. Validation: six office images. Three other rooms trained.
- Twenty mask/keypoint contact-sheet tiles visually inspected with view_image.
  Fixture, bolt, washer and clutter contours align; current/goal movement is correct.
- 398631 labelled pixels. 336 landmarks: 296 visible, 30 occluded, 10 off frame.
- Maximum calibration reprojection error: 5.684341886080802e-14 pixels.
- Four camera/visibility/class/holdout tests passed in 0.009 seconds.
- Immutable overwrite, duplicate shard and tampered frozen label were rejected.

Artifacts:
Raw: /private/tmp/rc-perception-smoke24-v4
Audit: /private/tmp/rc-perception-smoke24-audit-v4/validation.json
Contact sheet: /private/tmp/rc-perception-smoke24-audit-v4/contact-sheet.png
Snapshot: /private/tmp/rc-perception-snapshot-smoke-v4
Snapshot SHA256: 1825434f01235fab3fbcb109bdf9f3764aba8aa4e5af553cb2ccc50403bcef2d

Limitations:
The native Mac renderer warned of limited depth precision. The Modal rendering
pilot needs the same visibility audit. This small smoke sees five of the 14
classes, not exhaustive class coverage. There is no 10k/40k dataset claim, trained
checkpoint, GPU throughput measurement or manipulation gain from this task.
Ultralytics 8.4.216 is absent from the local engine environment; parent owns the
GPU smoke and actual resume/DDP checks. Upstream reference supports native DDP
timed stopping, rank-zero stop broadcasts and size overrides on resume, but does
not prove the pinned runtime:
https://github.com/ultralytics/ultralytics/blob/main/ultralytics/engine/trainer.py

Parent owns all Modal resources, cost caps and wide launches. No GPU jobs were
launched here. The README supplies commands and an explicit comparison against
the existing learned detector and classical baseline on untouched paired cases.

Next ready task:
Copy latest owned source; validate the Modal pilot; freeze the first 10k completed
images plus held office validation into v1; run separate two-minute GPU smokes,
then the allocated four-H100 segmentation and single-H100 pose jobs. Freeze
remaining data separately as v2. Require matched closed-loop evidence for promotion.
