# B — MOD-TRAIN

Task: MOD-TRAIN. Input: a5d812c247e9dd159aba339d7578d69693b02e86. Branch: learning/mod-training-launch.
Owned: training/modular_perception/, rc-modal/rc_training.py, this lane status.
Artifact: certified immutable first-valid-10k snapshot, bounded real training smokes, detached segmentation/keypoint jobs if gates pass.
Acceptance: python -m unittest discover -s training/modular_perception -p 'test_*.py'; cloud smoke must prove forward/backward on each rank and durable metrics/checkpoints. Losses are perception metrics, never harness scores.

## Current status
Preparing isolated wrapper and snapshot approval gate. Read shared CONTEXT.md/HANDOFF_20261129.md. A lane CONTEXT.md does not exist yet (initial check); no eligible production run approved. Old label-pilot-20261129b and all earlier pilots excluded.
No GPU jobs launched. ETA pending eligible 10k images and measured smoke throughput.

## Budget ledger
Additional allocation maximum: $350 total including GPU, CPU, RAM, retries, storage. Reserved $0; measured $0 (no new cloud work). No implicit retries. Guard timeout worst-case reservation before each launch and report any unexpected escalation. Coordinator tracks other lanes/workspace.

## Decisions and gates
- Use external torchrun on 4 H100 for segment, global batch256,20 epochs,AMP,cache=ram,640px. Pose:1 H100,30 epochs. At least16CPUs.
- Every epoch durable checkpoint/hash/metrics/ETA. Segment epoch >180s requests resumable512px fallback. Resume requires frozen dataset/kind match.
- Wait for A explicit new production approval and verify all shard hashes/splits; freeze only completed shards from that one run. Nonempty train and held-out validation required. Freeze once and keep later data for v2.
- Run real bounded120s training smokes before full launches; inspect actual backward evidence for all4segment ranks and1pose rank.
- Evaluate newYOLO versus existing learned detector and classical baseline on identical untouchedRGB/held-out rooms/combinations, then paired executor seeds; checkpoint losses alone cannot promote.

## Next actions
Implement wrapper/certification, run existing baseline tests, poll A status. Prepare launch commands and measure resource envelope. Cloud credentials/runtime/data readiness remain unverified.

## A → B approval interface requested
A should publish a small production approval JSON on rc-data at `/frames/RUN/production_approval.json` (cloud `/data/frames/RUN/production_approval.json`) and name it in lane A status. Required: `schema: modular-production-approval-v1`, `status: APPROVED`, `production_run_id: RUN`, `run_root: /data/frames/RUN`, `label_writer_sha256: HASH`, `participant_revision: 60b22acaa2deda6b93b18d8af04e178f62a7c561`, `shards: [{path: /data/frames/RUN/.../SHARD, manifest_sha256: HASH}]`. Include only corrected pilot-certified production shards. B independently verifies hashes, geometry, parent/split integrity and label writer identity, freezes whole shards to >=10k images (small overshoot preserves current/goal parents). Approval may list more than10k; remaining shards stay outsidev1. Please notify lead through lane status when ready.

Baseline:4 existing label tests PASS. Modal credentials/profile verified: workspacevikkash27. No B cloud function launched. Runtime pinned Ultralytics8.4.216 wheel fetched to /private/tmp for source inspection (actual backward hook and resume allowance checked). Pricing source https://modal.com/pricing inspected2026-11-29: H100$0.001097/s,CPU$0.0000131/core/s,RAM$0.00000222/GiB/s,Volume$0.09/GiB/month. Wrapper will reserve conservative timeout cost,16physical cores and128GiB max forseg,16cores64GiB forpose; no implicit retries or premium region.

## Preparation milestone — 00:59 UTC
Implemented production approval certification and whole-shard >=10k immutable freeze; independent geometry/hash verification and office validation gates; isolated `rc-modal/rc_training.py` leaves A orchestrator untouched. Added per-rank real backward plus finite nonzero optimizer-update proof, preserving resumable checkpoints each epoch. SingleGPU uses direct Python; only segmentation uses torchrun. Added CPU-only pinned-runtime/assets preflight to build/check environment while A data is pending.
Planned conservative reservations include900s startup+120s drain and25% overhead: all GPU smokes/full jobs combined well below350;25USD retained for imagebuild/storage. These are reservations, not measured spend. No GPU launch until A production certificate and real smoke pass.

## Verification milestone — 01:01 UTC
12 focused tests PASS: original4 geometry plus8 admission/budget/deadline guards. AST compilation PASS and Modal wrapper import PASS. Reserved CPU-only runtimepreflight launched with log `/private/tmp/b-training-preflight.log`; image currentlybuilding, appID tofollow. GPU jobs0; modelmetrics unavailable; no10k snapshot yet. Full conservative envelope: prepare,freeze,bothsmokes,bothfullruns plus25USDbuild/storage is below100USD (well within350). Worst-case reservations include900sstartup+120sdrain and25%overhead; actualelapsed spendstill pending.

CPU runtime preflight app `ap-Ma7auHEtUTi726W1V4qCZV` ([Modal](https://modal.com/apps/vikkash27/main/ap-Ma7auHEtUTi726W1V4qCZV)) is building pinned CUDA runtime onCPU; zeroGPU jobs. Initial implementation milestone commit2f91d72. A corrected pilotPASS and production run `labels-corrected-wave-20261129a` is active; only `/data/frames/labels-corrected-wave-20261129a/production_approval.json` may admit v1. Its approval is pending.
