# B ownership handoff

Transferred 2026-11-29T02:22:58.816466+00:00 to sole integration/release coordinator chat01a2251b-7ca9-73c3-ad5d-f86c77297864 and its fresh B worker. This operator has relinquished GPU mutation, launch, export and monitoring ownership. **All live jobs were left untouched.**

## Live app and calls

One app rc-modular-perception-training-b, ap-OhV8s4QmiVyPWblAHfGyPv: https://modal.com/apps/vikkash27/main/ap-OhV8s4QmiVyPWblAHfGyPv

- Main11s segmentation16epochs: `fc-01M8JGSS3XWX18N7DHQ0JP810G`, container ta-01M8JGSSGZGX438DR86BH9SWWR, actual1×H10080GB, fixedbatch64.
- Main11s pose16epochs + fast11n segmentation8epochs: `fc-01M8JH0KEG1TMGK4TNP91E2MSQ`, container ta-01M8JH0KS17Z4CR0R46HZE905R, actual1×A10G22.08GiB. Same physical GPU, two child processes; fixedbatches16/4, memoryfractions.65/.25. This is the A10 override of train_pose_and_fast_l4, **not an allocated L4**.
- Each physical call has21600s provider timeout and~21540s local wall guard, including staging. No90minute cutoff. No watchers or third fast GPU. Do not restart these jobs merely to change scheduling.

The parent now reports actual first fast epoch loss and supplied that telemetry to the successor. This operator did not independently retrieve the new numerical loss before transfer; use the successor's exact receipt. Last directly observed H100 staging was25,500/38,580 images at02:16:52,15.18MB/s average,~4min projected copy remaining then. Do not treat older CONTEXT “no loss yet” statements as newer than the transfer telemetry.

## Data, outputs and cache

Stable certified cutoff:456shards,68,400sourceimages, approval9fbdeafd07f2a88e18de41bae24dcdf1ab910a7e922ce6f539c06f00c673c4bd bundled from A. Maintrain36,060; fasttrain6,000; commonactiveval420parents/2,520images; protectedreserve29,820 nevertrain. Use actual post-scan denominators from launch/local-scan, not assumptions. Newer73,200 is v1, outside this cut.

rc-data mounted read-only. Writable output Volume **rc-perception-models**, /models (canonical root /__modal/volumes/vo-UsJBVHFPluaESz5L3kgtNZ).

Outputs under `/training/`:
- ssd-active2520-main-yolo11s-seg-16ep/
- ssd-active2520-main-yolo11s-pose-16ep/
- ssd-active2520-fast-yolo11n-seg-8ep/

Files: launch.json, metrics.json, epoch_metrics.jsonl, rank0_training_proof.json, weights/best.pt,last.pt,resume.pt,epochN.pt. Shared child raw logs are train.log. Immutable epoch checkpoints preserve optimizer state; do not start a fresh process over an optimizer-bearing output.

SSD root /tmp/rc-ssd-active2520-9fbdeafd07f2; shared fast index /tmp/rc-ssd-fast-active2520-9fbdeafd07f2. Bounded32copyworkers, source byte hashes checked, RGB copied once and hard-linked forbothheads, labels separate. No RAM image cache. Never restart a healthy optimizer to optimise staging.

Official Ultralytics8.4.216 local scan/cache reports are local-scan.json. Preserve full msgs/results, per-file/head/split reasons and excludedparent IDs. No global clipping/dropping of legitimate(0,0,0)anchors. Durable content/version/head/split keyed labels.cache blobs live under /label-caches/ and restore to fixed local paths. A previous partial0corrupt scan is not a completed-scan guarantee.

## First-best export — successor owns it once

**This operator has not executed the first-best candidate publisher.** Source helper training/modular_perception/publish_candidate.py is committed atd4c7efe; execute it CPU-only inside the existing SSD container (CUDA_VISIBLE_DEVICES empty, PYTHONPATH=/pkg:/app). It selects the immutable epoch matching nativebest, verifies byteidentity, CPUexports/checks ONNX and3realheldoutRGB forwards, and writes:
`/candidates/JOB/epochNNNN-SHA/{model.pt,model.onnx,export.json,candidate.json}` on rc-perception-models.

Check existing candidate.json first; helper is idempotent. Automated epoch8 exports may appear under JOB/epoch08-export/; final exports under JOB/export/. Do not publish twice or wait for both16epoch completions. LowAP is an explicit sensor-only candidate behindfallback, not promotion.

Candidate defaults are objectconf.25,NMSIoU.7,keypointconf.5, uncalibrated. Validation is every2epochs/final; epoch5 should cite actual evaluated epoch4. Root submission gate remains6/8zero-protective-stops plus4/20actual completion. Per-part AP/GT and per-seat AP/PCK/GT on currentactivevalidation remain required; no B claim that Stage1 is complete.

## Sources, lineage and budget

Exact deployed SSD/cache/worker sources and original receipts are pushed at2d2930d on learning/mod-training-launch; publisher-only additiond4c7efe did not redeploy/restart production. Basea5d812c. Ownedworktree /Users/vikkash/.codex/worktrees/mod-training-launch/reality-check-hack.15focusedtests passed.

Old mainpose fc-01M8JG07ZC0QPNWBNXSPB2PBPA is distinct from oldfast fc-01M8JG07V8S4R2GFGVQRGC2XES. Slow old maincalls had0updates/checkpoints and only Volumeheader scans when superseded. Their tails and exact retired watcher cancellation/teardown PermissionError are in evidence/. L4 fc-01M8JGSSB0TPVGTX6DGFV6Y5QG was cancelled whilebacklog1/0runners before the actualA10 fallback. Do not revive stale calls.

Conservative B ledger 228.0108USD /285USD, separateV0 allocation65USD. Fast shares the fundedposephysicaljob. Local authority: .local/mod-training-b/budget.json; evidence/reservation-ledger.json may be an older snapshot. Parent coordinates workspacebilling. No new budget/launch action was taken during this transfer.
