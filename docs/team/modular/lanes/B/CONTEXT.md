# B — sole perception training app

Updated 2026-11-29T02:14:20.515629+00:00. Latest operator instructions supersede earlier schedules. Historical handoffs remain in evidence/context-through-0212.md and Git.

## Live physical jobs

One deployed app: **rc-modular-perception-training-b**, app **ap-OhV8s4QmiVyPWblAHfGyPv**. [Dashboard](https://modal.com/apps/vikkash27/main/ap-OhV8s4QmiVyPWblAHfGyPv).

- **Main YOLO11s segmentation16epochs:** call `fc-01M8JGSS3XWX18N7DHQ0JP810G`; container `ta-01M8JGSSGZGX438DR86BH9SWWR`; actual **one NVIDIA H10080GB HBM3**,79.19GiB visible. Fixed batch64. Actual allocated02:05:40; currently staging locally, no supervised loss/checkpoint yet.
- **Main YOLO11s pose16epochs + fast YOLO11n segmentation8epochs together:** call `fc-01M8JH0KEG1TMGK4TNP91E2MSQ`; container `ta-01M8JH0KS17Z4CR0R46HZE905R`; actual **one NVIDIA A10G**,22.08GiB visible, allocated02:09:24. Two child training processes share this single device and one SSD RGB union. Fixed mainpose batch16/memory fraction.65 and fastseg batch4/fraction.25. No concurrent GPU-wide batch profiling. Both await complete SSD staging and official local scans before training.
- The L4 request `fc-01M8JGSSB0TPVGTX6DGFV6Y5QG` had backlog1,0allocated runners and was cancelled before A10 fallback. Useful fast pending time was already >5min, so no fresh5min clock was started. No separate fast GPU remains. No claim about a provider/workspace quota cause.

All GPU calls are direct deployed fn.spawn, six-hour provider ceilings and full funding. No watchers, no new smoke, no multi-GPU request. Main pose exports epoch8 for the fast pair and continues the same optimizer to16. Main segmentation has its own GPU. Best/last/resume and immutable epoch checkpoints commit to Volume every epoch.

## Immutable data and eligibility

Source cutoff remains A's **456 certified shards /68,400 images**, approval SHA `9fbdeafd07f2a88e18de41bae24dcdf1ab910a7e922ce6f539c06f00c673c4bd`, bundled into the image from A's local receipt. Newer73,200 data is for v1, not this cut. No source image copy was uploaded back to saturated rc-data.

Main train: **6,010 parents /36,060 images**. Active validation: deterministic **420 complete parents /2,520 images**, stratified by room/task and identical across main/fast. **4,970 protected parents /29,820 images remain excluded**, never moved to train. Original val has2,040office-only parents,2,537combo-only,813both; zero original val parents are train eligible. Fastseg uses1,000representative train parents /6,000images and the same2,520val.

Validation runs every2epochs and final. Epoch5 reports latest actually evaluated epoch4, not fabricated epoch5AP. Fresh10 production overlay PASS was confirmed by the parent at01:40UTC, both roles/all cameras/four rooms. QA's20 sampled image/head pairs passed, including15legitimate out-of-frame(0,0,0)anchors. No global clipping or dropping is applied.

## SSD staging and cache integrity

Input **rc-data is read-only**. Outputs/checkpoints/caches use **rc-perception-models**, mounted/models, canonical root `/__modal/volumes/vo-UsJBVHFPluaESz5L3kgtNZ`.

Fixed local root `/tmp/rc-ssd-active2520-9fbdeafd07f2`. No existing production tar archive was provided;32bounded copy workers read trusted exact source names without a serial per-file stat pass. Each RGB is copied/hashed once, hard-linked to both head layouts, with separate segmentation and pose labels. Every copied byte is compared to the certified manifest hash. Shared pose/fast copies their union once. Image RAM cache is disabled; training/scanning reads SSD PNGs.

Official pinned Ultralytics8.4.216 verifier scans both label heads locally. All affected per-file/per-split reasons, full msgs/results, corrupt/missing/empty counts and explicit excluded parent IDs go to JOB/local-scan.json. Only official rejects can exclude a complete six-view parent; legal invisible zero anchors remain. True train/val denominators are rewritten and reported before model start. A completed scan is required; earlier partial0corrupt counts are not a guarantee.

labels.cache stays local during scan. Durable cache paths are content-addressed under rc-perception-models:/label-caches/ULTRALYTICS_VERSION/CACHE_VERSION/HEAD/SPLIT/CONTENT_KEY/BLOB_SHA/. Cache keys include source image/label digests, exact fixed local paths, head/schema and split/subset. Main and fast segmentation train caches have separate keys; pose/seg have separate local labels. Reuse checks official hash/version and restores the same fixed local cache path. Immutable blobs avoid cross-head/subset races.

Latest measured main staging02:10:14:2,500/38,580 images,705,964,278bytes in74.71s,9.45MB/s average; projected remaining~18min at that early average. This is an I/O projection, **not training ETA**. Throughput was rising as workers warmed. First actual loss and completed local epoch are still pending; only then report measured epoch time and model ETA.

## Exact lineage and preserved evidence

`fc-01M8JG07ZC0QPNWBNXSPB2PBPA` was the old **MAIN pose**, not the cancelled fast model. Old fast `fc-01M8JG07V8S4R2GFGVQRGC2XES` was cancelled around01:52 for main priority. Its replacement GPU call `fc-01M8JG1EFC1PZGFY9KSRMH13HA` was then retired before co-location; it has no separate allocated GPU now.

Old main seg `fc-01M8JG083R2SD599CEB02BA9R5` and old main pose were pre-loss slow Volume scans: pose5,301/36,060 at14%, seg6,952/36,060 at19% around01:57,~20–35images/s, projecting another15–25min for header scan alone. Neither had rank0 update proof, metrics or checkpoint. They were replaced under explicit pre-loss authorisation; no healthy optimizer was discarded. Raw scan tails are retained in /private/tmp/b-*-pre-ssd-tail20.log and will be copied to evidence.

Exact retired watcher `fc-01M8JE1M9MNDAAT516AFPHGCSR` tail20 is evidence/retired-controllers/fc-01M8JE1M9MNDAAT516AFPHGCSR-tail20.log. It shows cancellation/KeyboardInterrupt during volume.reload, then error-handler mkdir after teardown: PermissionError[Errno1] '/data/training-watchers'. This is cancellation cleanup, not a model failure. New work uses direct trainers and checks actual canonical mounts.

Actual pilot runtime receipt retained: pose120s PASS, boxmAP50=.61165, posemAP50=0 on42held-out pilot images. It is not production or manipulation performance and never enters this production data.

## Metrics and next evidence

Physical call paths:
- rc-perception-models:/training/ssd-active2520-main-yolo11s-seg-16ep/
- rc-perception-models:/training/ssd-active2520-main-yolo11s-pose-16ep/
- rc-perception-models:/training/ssd-active2520-fast-yolo11n-seg-8ep/

Each has launch/metrics/epoch_metrics, weights/best.pt,last.pt,resume.pt,epochN.pt and export/model.onnx when ready. Main epoch8 exports to epoch08-export/ before continuing. No production mAP or completed epoch exists yet.

Per-part mask AP50/AP50–95/P/R and GT counts, and per-seat localisation AP/PCK@5/10 original-image pixels with visible/occluded and missed counts remain mandatory before Stage1 is ticked. Seats are fixture landmarks, not part classes; washer-on-bolt has no dedicated landmark. V0's existing held-out evaluator must use the current2,520val and reported exclusions, not the superseded3,564-frame tranche. Larger models wait until a useful measured candidate/harness comparison. No FLUX or generic-policy work in B.

## Budget and ownership

B cumulative cap **285USD**, with separate V0 suballocation65USD under original350USD total. Current conservative B reservation **228.0108USD**, including historical attempts,25build/storage, retained pre-loss scan costs and full6h physical-job funding. Fast shares pose's already funded physical GPU; no second GPU charge per fast process. Only never-spawned legacy reservations were released with preserved zero-child/zero-runner receipts. All billing stays coordinated with the parent; no automatic overspend.

Owned paths: training/modular_perception/, rc-modal/rc_training.py, this lane. Branch learning/mod-training-launch; basea5d812c. Source checks15focused tests PASS. Current CPU/GPU allocation and staging are real; loss, complete epoch, production AP and harness completion remain unmeasured.


## Subsequent-run sharded archive coordination

A owns MOD-INPUT-ARCHIVE in the isolated `data/mod-input-archive` tree. The training helper owner confirmed it will start no duplicate archive build. Canonical interface is `/Users/vikkash/.codex/worktrees/mod-label-wave/reality-check-hack/docs/team/modular/lanes/A/ARCHIVE_CONTRACT.md`. It pins approval9fb and parent map562, includes the 6,010train/420active-val parents, and stores one RGB payload shared by segment/pose aliases with original head labels. All TAR members use a `shards/ID/` prefix and regular-file payloads. Validated POSIX hardlinks are created from JSON aliases after source byte checks. Per-TAR/index/file hashes and native images/labels topology are pinned. A will publish exact output URI and a fresh CPU-only full-coverage timing receipt. B owns consumer adoption at a subsequent run boundary. Existing active B staging and GPU calls retain their launch inputs.

## Early candidate publication
The first actualbest.pt will be exported immediately onCPU inside its existing SSD container, using immutableepochN.pt and matchingepochmetrics, withoutwaiting8/16epochs or anotherGPU. Helper `publish_candidate.py` can be executed via containerexec with CUDA_VISIBLE_DEVICES empty; it emits rc-perception-models:/candidates/JOB/epochNNNN-SHA/{model.pt,model.onnx,export.json,candidate.json}, actualcheckpoint/ONNXhashes and explicit measuredvalidationepoch. Defaultsconf.25,NMSIoU.7,keypointconf.5 remainuncalibrated andreported. LowAP is a sensor-only integrationcandidate behindfallback, never automaticpromotion; rootretains6/8zero-stops+4/20actual gate. Exactinput-index metadata is persisted for optimizer-bearing resume. ThisCPUhelper doesnotrestartorchange currenttraining/stagingcalls.

## Ownership relinquished 2026-11-29T02:22:58.816831+00:00
Control transferred to coordinator chat01a2251b-7ca9-73c3-ad5d-f86c77297864 and freshB. See HANDOFF.md for exact live handles, paths, code commits and first-best export contract. Parent reports actual first fast epochloss; successor has exact telemetry. This operator has not run the candidate publisher. All live jobs remain untouched; no further monitoring, mutation or launch by this operator.
