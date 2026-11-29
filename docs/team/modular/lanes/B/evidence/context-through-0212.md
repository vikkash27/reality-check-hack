# B — MOD-TRAIN

Updated 2026-11-29T01:21:40.926742+00:00. Interim source milestone; cloud work continues.

Task: MOD-TRAIN. Owner: Vikkash / B. Input: a5d812c247e9dd159aba339d7578d69693b02e86.
Branch: learning/mod-training-launch. Owns training/modular_perception/, rc-modal/rc_training.py and this lane.
Acceptance: focused tests; actual finite forward/backward and nonzero update on every required GPU rank; certified immutable production snapshot; durable epoch checkpoints and metrics. Perception metrics never count as harness scores.

## Current result and blockers

- **Pose real two-minute runtime smoke PASS.** App ap-Ge0JK4a1XZYHCAMsyixjIJ, job b-pose-pilotd-smoke-20261129f. Actual H100 training, 20 epochs, 141.6508s wrapper wall time; native training budget 120s. This uses only the explicitly approved corrected pilot d: 108 train / 42 validation images. It is smoke-only, never production training data.
- **Actual final pilot validation:** metrics/mAP50(B)=0.61165; metrics/mAP50-95(B)=0.26563; metrics/mAP50(P)=0; metrics/mAP50-95(P)=0. These are fixture box and keypoint AP on 42 held-out pilot frames, respectively. No task-completion/harness claim. Final validation losses are finite; early FP16 validation NaNs are explicitly retained in epoch history.
- **Segmentation H100:4 scheduling not established.** Live smoke app ap-LHI2hvr1ArcAulSSuNO4HD, job b-seg-pilotd-smoke-20261129f. No four-rank logs/proofs yet. Full segmentation cannot pass its gate until actual finite updates on all four ranks exist. A read-only private metadata query returned UnimplementedError; no silent hardware fallback.
- **First production snapshot freeze detached and running.** A approved >=10k images from labels-corrected-wave-20261129a. Independent CPU freeze app ap-s8frv2OFF2MA0P9NlnwIb5, job b-first10k-freeze-now. No GPU smoke dependency delays disk work. Certificate completion is required before full training.
- **Independent durable v1 watcher live.** It launches each full trainer on its own gate; a pending sibling does not delay a ready trainer. Details below.

## Actual smoke evidence

Pose rank0: NVIDIA H100 80GB HBM3; finite forward loss 288.42627; finite scaled gradient max 52224; nonzero parameter delta 0.00166034698. Ten initial scaled overflows were legitimately skipped by AMP before a finite real update. Peak allocated memory at last saved epoch: 7.4544GiB. Actual epoch20 duration: 1.048s before Volume commit/drain. Global smoke batch32; actual 108 unique train images, repeated only through epoch cycling.

Pilot snapshot SHA: d89d7465ad6e20269106b6889b89f0985553f4f34a717d2d3e7f50d8982f1543.
Training source SHA: 231a72a6ccc6dd37a052e17c9b0a4c3407a090023e010dc7111dc095c92331f6.
Pre-strip epoch20 checkpoint SHA: aa6085c04ea0a94281ce3deb2839f495bee7df136fab5541dd582ab8a5ca0fcb. Use immutable epoch19.pt for this hash; last.pt/best.pt are stripped after final evaluation and have their own hashes.

CPU inspection of immutable epoch11: every state tensor finite; actual held-out RGB raw forward finite with shape [1,47,8400]. CPU child-process Modal import and actual Volume commit also PASS.
Runtime: Ultralytics8.4.216, torch2.9.1+cu128, torchvision0.24.1+cu128. Initial asset hashes are in evidence/runtime-preflight.json.

Actual JSON evidence: evidence/pose-smoke-f-result.json, runtime-preflight.json, checkpoint-inspection.json, pilot-pose-onnx.json and reservation-ledger.json.

## Live handles and limits

Volume: rc-data. Sole production source: /data/frames/labels-corrected-wave-20261129a/production_approval.json. Expected writer SHA: 88bca495bb5c63815d0932ea5275ac85b7bea18cefd7f6395cc52392c2f19b6a. Participant revision: 60b22acaa2deda6b93b18d8af04e178f62a7c561.

Frozen target: /data/datasets/labels-corrected-wave-20261129a-first10k-b1. Freeze verifies approval, every selected hash, exact masks/projections, unique parents and office holdout, then copies whole completed shards to >=10k images. Later shards never append. All old pilots are excluded from production.

Watcher app: ap-wnxcOmF6qeMZT4abxIA0UT. FunctionCall: fc-01M8JE1M9MNDAAT516AFPHGCSR.
State: /data/training-watchers/b-production-watch-20261129b/state.json. Every spawned call ID and completed result is persisted there.

- v1 segment job: b-production-watch-20261129b-segment. H100:4 external torchrun, global batch256, 20 epochs, AMP, RAM cache, 640px; 16 physical CPUs/128GiB; 90-minute hard timeout.
- v1 pose job: b-production-watch-20261129b-pose. H100, batch64, 30 epochs, AMP, RAM cache, 640px; 16 physical CPUs/64GiB; 90-minute hard timeout.
- Full trainer gate: that kind's actual pilot runtime PASS plus matching training source and immutable production certificate. Segmentation >180s/epoch saves optimizer state and resumes at512 within the original timeout/reservation.
- Watcher: 30-minute bounded gate wait per unlaunched kind, 3-hour hard timeout, absolute deadline2026-11-29T05:00Z. No automatic retry. CPU freeze is separately detached. Failed/blocked kinds do not prevent a ready sibling from launching.
- Exports: b-production-watch-20261129b-segment-onnx and -pose-onnx, separately spawned CPU jobs after each full run succeeds.

Monitoring:
```
modal volume get rc-data /training-watchers/b-production-watch-20261129b/state.json /private/tmp/b-watch-b-state.json --force
tail -20 /private/tmp/b-production-watch-b.log
tail -20 /private/tmp/b-first10k-freeze.log
tail -20 /private/tmp/b-seg-pilot-smoke-f.log
```
A full-job ETA remains pending its first measured production epoch; each is bounded to90minutes. No production validation mAP exists yet.

## Checkpoint and C loader interface

/data/training/JOB/weights/{best.pt,last.pt,resume.pt,epochN.pt}, metrics.json and epoch_metrics.jsonl. Every saved epoch has checkpoint SHA, ETA and GPU memory; resume.pt retains optimizer state. Full results require wrapper_result.json PASS. This is not a promotion gate; paired observation-only harness evidence remains necessary.

C requested static640 ONNX, opset17, FP32, batch1, nms=False, dynamic=False. CPU export and actual held-out RGB ONNX Runtime forwards PASS for pilot pose: /data/exports/perception/b-pose-pilotf-onnx/model.onnx. ONNX SHA72c78a7a3f4837c8607f3eff92883b7cfd8b8acd25111f906e7d1a2db6bd9d92; source best.pt SHAacdd85944ac61aa371a3bf429d358f3a2d6c2494b3a49d0dd324001b11730b4d. Raw output [1,47,8400]. This artifact has production_eligible=False. export.json includes exact class/keypoint order, input/output layout and training revision. C has been notified.

Production exports use /data/exports/perception/b-production-watch-20261129b-{segment,pose}-onnx/ with model.pt, model.onnx and export.json. Segment has14 classes:13 parts plus fixture. Pose has1 fixture class and14 landmarks.

## Coverage and remaining measurements

Label vocabulary explicitly covers bolts M16x50/M24x70/M30x100; nuts M12/M16/M20/M24/M30/M36; washers M12/M16/M20/M33; fixture. Landmark order covers block top4, bores M16/M24/M30, hex pockets M24/M30/M36, tray inner4. Current/goal wrist/left/right views preserve common parent IDs. Office is held out.

Observed production class/split counts, seat/clutter/layout/goal coverage and per-class held-out AP are **not yet reported**. The freeze certificate includes per-source geometry audits and visible-instance counts; use these plus source records to report omissions. A declared class vocabulary does not establish actual coverage. Per-class model AP and office/held-combination subsets still require validation of trained checkpoints. Generic scene parsing remains the objective; pose smoke AP0 is not a useful keypoint model.

After real11s segmentation and pose finish, keep11s as champion and evaluate11m-seg on the exact same split. Consider11l only if measured headroom justifies it. Selection requires validation mAP and matched observation-only harness completion; no classifier-only promotion. No FLUX launch.

## Budget and latest user adjustment

Original B allocation350USD total. New dedicated v0 chat owns both v0 jobs and the extra one-epoch200-real-production-image smoke, with65USD taken from B. **This lane's cumulative ceiling is now285USD including earlier work.** Local guard and ledger have been reduced accordingly. Existing v1 launches continue independently; coordinate the shared200-image proof when published, without cross-lane waiting.

Current pessimistic reservations: 219.8563USD, including25USD build/storage and retained reservations for stopped/failed attempts and unused old watcher a plans. Provider billing is shared/lagged; this is a reservation, not measured spend. No implicit retries, premium region or nonpreemptible multiplier. Future launches reserve worst-case timeout +900s startup +120s drain with25% overhead. Recheck before any challenger or retry; warn lead before exceeding285USD.

## Implemented, tested and blocked

Implemented: production certification, explicit pilot-only smoke path, native optimizer proof hooks, per-epoch durable resume/checkpoints, explicit nonfinite-metric reporting, independent durable launcher, strict budget/deadline guards, static ONNX export.
Tested:13 focused tests PASS, Modal wrapper import PASS, actual CPU runtime/child Volume commit PASS, actual pose H100 smoke PASS, actual CPU ONNX checker and3 held-out RGB forwards PASS.
Not established: actual4H100 DDP execution; production freeze completion; full production models; per-class AP; matched harness improvement; larger challenger.

Resolved smoke findings: Modal /data is a symlink (logical paths preserved with traversal guards); subprocess needed /pkg for Modal SDK; normal initial AMP scaled overflows must be skipped; native optimizer hooks preserve timed scheduler rebuilding; undefined early validation values must be explicitly reported. Old buggy pilotb never entered training. Earlier failed/cancelled calls remain recorded in the budget evidence.

Milestone 2026-11-29T01:22:37.964315+00:00: public Modal app state confirms CPUfreeze1active container and independentwatcher1active container. Segmentation f still0containers. FullGPUstarttimes arethereforeunconfirmed, notinvented. Newshared200-imageproductionproof ispendingthe dedicatedv0owner; currentwatcher uses each f result path. Ifsharedproofarrivesfirst, verify exacttraining source/rank/batch compatibility before repointing a v1 gate; do not edit the existing immutable f results or claim its4GPUexecution.

## Freeze cancellation and recovery 2026-11-29T01:28:55.998418+00:00
Server logs establish the first CPU freeze input was cancelled at01:24:21–01:24:22 after about7m44s, before any snapshot/partial publication. App state alone was misleading; it was no longer doing an active copy. Local caller cleanup is a possible cause, not proven. New freeze uses true `.spawn()` plus immediate return and a persisted FunctionCall, avoiding caller cancellation semantics.
Replacement app ap-GXWIHn5p5Nn2ahAAfDoOFW; FunctionCall fc-01M8JEMVY7697NAEDSRGBMHHTX.16CPU/16GiB,30min hard timeout, no retries. Current graph initiallyPENDING (CPU allocation not yet established). Progress artifact `/data/datasets/labels-corrected-wave-20261129a-first10k-b1.freeze_progress.json` records per-shard audit/copy completion and elapsed time once running. No rerender or duplicate GPU job.
Certification now audits independent shard hashes/geometry concurrently on16workers, then reuses those audited manifests while verifying every copied byte against its approved source digest. This removes repeated serial source-hash passes without weakening copied-byte integrity. A mutation-after-audit regression proves changed bytes are rejected and the incomplete snapshot is removed.14focused testsPASS.

## H100:4 capacity quantified
At01:28, FunctionGetCurrentStats for fu-xnvcsPsSJu3EapZJofM3wO returned backlog1 and no active containers; appcreated01:12:52, waiting>15minutes. Serverwarning01:14:48 explicitly says waiting for GPU_H100 capacity. Official https://modal.com/docs/guide/gpu confirms requests above2GPUs usually wait longer, and H100 may receive a no-cost H200 upgrade automatically. Keep real4GPU request queued; the separately owned1H100 sidecar provides the early segment candidate. Alternatives requiring deliberate coordination are explicitH200:4 (higher list price) or2GPU training (doesnotcertify4ranks); neither is launched or silently substituted.

Updated pessimistic Bv1 reservations 220.7203USD /285USD, retaining cancelled calls. Separatev0 suballocation65USD remains with its owner.

## 01:34 job/ETA report — deployed continuation 2026-11-29T01:32:59.908212+00:00
No v1 GPU has been duplicated. The single-H100 early segment run remains with the separate sidecar. Stage1 is **not complete**: certified data exists at A, but B immutable copy and production model metrics are still pending.
Deployed app name `rc-modular-perception-training-b`; deployment https://modal.com/apps/vikkash27/main/deployed/rc-modular-perception-training-b. True deployed spawn handles: freeze `fc-01M8JEWBTGCR5YJ62FH7ENK24V`; controller `fc-01M8JEWC21FQW8JB185EE9G032`. Deployed at01:31:45, spawned around01:31:55. Independent +5minute persistence verification is due around01:37 and will save call/state evidence. Superseded pending ephemeral freeze and empty-child watcher b were cancelled; existing full-job reservations and output IDs are transferred unchanged to controller c.
Controller state `/data/training-watchers/b-production-watch-20261129c/state.json`. Full output IDs remain `b-production-watch-20261129b-segment` and`-pose`; each launches on its own smoke and snapshot gate. Full functions now have the user-required6h Modal ceiling. Independent daemon wall-stop kills the container at90minutes, child subprocess stops earlier, and controller cancels at92minutes from dispatch. Reservation still covers enforced local90minutes plus900s startup+120s drain and25% margin; it does not assume a6h training budget. Resume and Volume commits remain per epoch. CPU certification is30minutes per attempt, retries2; the ledger now reserves all3 attempts.
Real mAP remains the measured pilot fixture result: metrics/mAP50(B)=.61165, metrics/mAP50-95(B)=.26563, metrics/mAP50(P)=0, metrics/mAP50-95(P)=0 on42 held-out pilot images, app ap-Ge0JK4a1XZYHCAMsyixjIJ. These are not production or manipulation scores. Pose has a verified120s actual H100 runtime gate. Segment f is still the one true H100:4 request, actual backlog1 and0containers; no4rank proof or meaningful training ETA exists. Pipeline ETA is conditional on CPU scheduling/certification and H100:4 allocation; every full trainer has the90minute measured-wall budget, regardless of6h provider ceiling.

## Shared-file coordination with V0
Read `/Users/vikkash/.codex/worktrees/modular-integration/reality-check-hack/docs/team/modular/lanes/V0/CONTEXT.md`: V0 smoke has300 actual production images (222train/78val), segment one-epoch call fc-01M8JEN4QGDX2XDR2AEDZN3W7T and pose fc-01M8JEN5JCSC66NP6PEETDSA16, on separate1H100s. Actual results were still pending at01:30. Their one-rank proof cannot certify this lane's4GPU DDP; no existing result is overwritten or relabelled. B full pose already has its own real runtime PASS and can proceed independently when the immutable10050 is ready.
V0 deployed the needed held-out evaluator at eval/mod-v0-validation@3a51cf2. It reports per-part mask AP50/AP50–95/P/R/GT counts, plus visible bore/hex/tray localisation AP and PCK@5/@10 original-image pixels with missed and GT counts. Seats are named fixture keypoints, not independent part classes; tray uses its corner-derived geometry. Request these results on all3564 validation frames before Stage1 is ticked. Unrepresented part/seat types must remain unsupported. Washer-on-bolt goals lack a dedicated landmark, so that omission must be explicit. B will consume those shared results rather than duplicate the evaluator or early segment GPU run.

New enforced v1 reservation ledger: 223.5716USD /285USD; separatev0 remains65USD. Six-hour provider ceilings are paired with two independent local wall stops; no increment beyond this allocation is authorised.

## Incoming V0 transfer — 01:39 UTC

B owns the only real training app and both full launches. The cross-checked input receipt file is /Users/vikkash/.codex/worktrees/modular-integration/reality-check-hack/docs/team/modular/lanes/V0/evidence/verified-shard-receipts-456.json (SHA256 6294894620d03bbaef6a9156d7bbedbc0e6c010aac2acda18fb1c93a6606e105). All 456 hashes matched a fresh independent mount, 11,400 unique parents, 36,060 train and 32,340 validation. A is publishing the corresponding production approval at an immutable rc-data path. V0 is supplying direct lists and has disabled its full dispatchers. Use A's most recent full certified inventory at freeze. This feed is separate from the original first10k certificate. More receipts and paths in shared integration docs/team/modular/lanes/V0/CONTEXT.md.

A immutable production approval: rc-data:/frames/labels-corrected-wave-20261129a/certifications/production-approval-certified456-20261129T0139.json, sha256 9fbdeafd07f2a88e18de41bae24dcdf1ab910a7e922ce6f539c06f00c673c4bd. Identical local evidence is in mod-label-wave/docs/team/modular/lanes/A/evidence/production-approval-certified456-20261129T0139.json. A initiated upload; digest-check the file before freezing.

Provider rejected new metadata writes: too many layers in volume. Bundle A local approval 9fbdeafd… in B image or mount so the run can start independently of cloud certificate upload. Read the existing immutable shard bytes. Separate writable output Volume or ephemeral SSD training staging avoids adding layers to the saturated input Volume.

Existing direct-list helper, if needed by the B implementation: /Users/vikkash/.codex/worktrees/mod-v0-training/reality-check-hack/training/modular_perception/direct_lists.py. build_direct_lists reads every listed shard manifest and records hash, checks six grouped views per parent, split and office exclusion, then writes absolute image lists and both YAMLs to the chosen new output volume. It relies on A verified payload digests, with image+label digests retained in references.jsonl. For this format export validation reads val.txt; Ultralytics label cache must be node-local or remain unwritten on the read-only rc-data mount. No additional launch or gate requested.

## Revised active validation — immediate split decision

Across the 456 certified shard receipts, **zero validation parents can move into training** while preserving the office and held-out-combination exclusions. I cross-checked each shard’s actual room, split counts and released task split. Eligible train remains 6,010 parents / 36,060 images. Current 5,390 val parents consist of 2,040 office-only (12,240 images), 2,537 combo-only (15,222 images), and 813 held out by both (4,878 images). Selecting 420 whole parents for active validation yields 2,520 images; remaining 4,970 protected parents / 29,820 images are reserved. Never promote reserve to train. Deterministic stratified parent manifest and hash follow.

## Active parent split delivered

Immutable manifest /Users/vikkash/.codex/worktrees/mod-v0-training/reality-check-hack/docs/team/modular/lanes/V0/evidence/parent-split-certified68400-val2520-v1.json, SHA256 562425888889dda8fe05c43efe29d0d993a473ac02b19f54cb1a9299649c801f. The active set is 6,010 train parents/36,060 images and 420 validation parents/2,520 images. Exclude the remaining 4,970 protected parents/29,820 images from both train and active validation. Validation represents all 71 tasks, 131 protected task×room strata, and 223 office, 61 real-cell, 68 workshop, 68 industrial-bay parents. Protected categories in active validation are 159 office-only, 197 combo-only, 64 both. Use parents[parent_id] to assign each complete six-view scene; load original source path/split, never derive a file path from the new active assignment. Guard is training/modular_perception/parent_split.py::assign_parent on learning/mod-v0-training. All 11,400 guarded parents checked, all 420 attempts to inject active protected parents into train rejected; repeated manifest reproduced byte-for-byte. Use the same hash on fast and main jobs.

Physical support pose v1 is generating one bounded 120-image production relabel (9 train / 11 active-val parents) from the revised split SHA562425888889dda8fe05c43efe29d0d993a473ac02b19f54cb1a9299649c801f. Call fc-01M8JFZQEQ63AR99B5PEHER1J3, rc-physical-support-labels-v1, new output Volume rc-pose-support-v1 mounted /pose-data. Contract kpt_shape[18,3], original14 fixture slots + bolt_tip, bolt_under_head, nut_top_center, washer_top_center. Classes fixture,bolt_post,nut_support,washer_support; unused slots visibility0. Each host gets own bbox/row and explicit host identity/orientation sidecar. Existing14-point head requires explicit new18-point class-aware training/decoder for this dataset. Generator source /Users/vikkash/.codex/worktrees/mod-seat-labels/reality-check-hack/data_pipeline/modular_perception/support_labels.py. Output admission pending exact visible-case validation. No pose training launched by this worker.

## Pose v1 production batch finished — B handoff

rc-pose-support-v1:/datasets/support-pose-v1-20261129a/data.yaml (mount this volume at /pose-data). Deployed CPU relabel fc-01M8JFZQEQ63AR99B5PEHER1J3 returned success, 4 shards/20 parents/120 images, 54 train and 66 active-val. New schema 4 host classes, 18 keypoint slots. Visible train/val counts: physical bolt tip 17/22, under-head bearing 11/20, nut top centre 75/66, washer top centre 54/44. All 4 shard validators passed. No GPU job or smoke launched. B owns v1 training integration, separate head or compatible 18-point model schema. First 30/30 regenerated RGB hash identities independently verified and overlay reviewed; complete batch readback and final SHA follow.

Pose support v1 batch terminal SUCCESS (fc-01M8JFZQEQ63AR99B5PEHER1J3), four shards/120 images in146.54s. Direct dataset configuration is rc-pose-support-v1:/datasets/support-pose-v1-20261129a/data.yaml; mount this v2 Volume at /pose-data.54train/66val images,20 parents from the revised2520val manifest. Physical support visible counts train/val: bolt_tip17/22, bolt_under_head11/20, nut_top_center75/66, washer_top_center54/44. All four projection/host/visibility validators PASS. Single18-point4-class head requires changing both model class/keypoint shape and downstream decoder; original14-point fixture head is still available independently. Batch root /pose-data/frames/support-pose-v1-20261129a/batch-result.json. Permanent overlay /Users/vikkash/.codex/worktrees/mod-seat-labels/reality-check-hack/docs/team/modular/lanes/POSE_V1/evidence/b30-visible-cases.png. Final independent readback is underway; no model launch by this data worker.

## SSD staging handoff in progress

The local f-source-compact.tar contains only 11 entries for one imitation episode; it cannot stage this run. The source of truth remains the 456 immutable shard paths in the approval SHA 9fbdeafd… plus the exact 420 active parent IDs from split SHA 56242588…. The current B image index builds a separate active panel through choose_parents; please pin the supplied parent map on both new staged jobs. Source images stay at each original split even when excluded. Stage active files at a local path beneath /tmp or node scratch and point Ultralytics YAML/list entries there; an index under /tmp with RGB entries under /data still reads the Volume every epoch. V0 worker is checking published tar artifacts or providing a staging helper. No new archive-build job will be started without alignment with B.

## SSD staging assist — ownership and integration contract

V0 staging worker is inspecting existing archives and will own only a reusable per-node helper in its isolated mod-v0-training tree. Current B image_index.py chooses validation parents independently. The SSD route will enforce the exact delivered parent map SHA256 562425888889dda8fe05c43efe29d0d993a473ac02b19f54cb1a9299649c801f, with 420 fixed active-validation parents on fast/main and protected reserve excluded. Existing running jobs retain their original launch identity until B explicitly adopts the new route. No dedicated tar build, GPU, watcher or duplicate reconstruction is being launched. Please retain B ownership of trainer integration and provide an existing node for a bounded copy/read probe if available. Irrelevant /private/tmp/f-source-compact.tar is one imitation episode, not this perception dataset.

POSE V1 READY. Independent readback PASS:4shardmanifest/lineage hashes,120/120RGB identical to certified originals, exact object geometry within1e-7. Release rc-pose-support-v1:/datasets/support-pose-v1-20261129a/release.json SHA9090517fd723184470756d7266ab2edd1108dbc81bc2456618a41a31d8ed98b1. YAML/list paths verified present. Same generation call terminalSUCCESS at01:56:18UTC. Permanent handoff+overlays: mod-seat-labels/docs/team/modular/lanes/POSE_V1/. Use explicit18kp4class model/decoder and same host segmentation fusion when integrating, as documented.

## Pose scanner failures and staging lineage

Separate label QA owns the source of the reported ~5% scanner failures. V0 will retain, for each staged file, original source path, parent ID, local relative path, and expected/observed SHA; staging_failure.json preserves the offending file. No silent exclusions. Proposed derived-repair exchange for QA and B: schema modular-approved-label-overlay-v1, status APPROVED, source_approval_sha256, parent_split_sha256, files keyed by ORIGINAL_ABS_LABEL_PATH with source_sha256, derived_path, derived_sha256. Require a pinned overlay manifest SHA. Overlays may only replace label bytes, with verified original hash; source and original RGB stay immutable. B owns Ultralytics cache restore/persist. V1 will be assessed once QA identifies the actual parser cause.

## Verified per-node SSD helper delivered

Helper source /Users/vikkash/.codex/worktrees/mod-v0-training/reality-check-hack/training/modular_perception/ssd_staging.py, with parent_split.py alongside. Copy these modules into B's image payload under B ownership and bundle the exact parent map at /app/parent_split.json. Default pins are approval 9fbdeafd07f2a88e18de41bae24dcdf1ab910a7e922ce6f539c06f00c673c4bd and split 562425888889dda8fe05c43efe29d0d993a473ac02b19f54cb1a9299649c801f.

The normal per-node command is:

```sh
python -m training.modular_perception.ssd_staging --approval /app/production_approval.json --parent-map /app/parent_split.json --kind segment --destination /tmp/rc-ssd-segment-562425888889-main --workers 16
```

Use kind pose and its own destination on the pose node. The returned dataset directory is compatible with existing verify_index and train(dataset,...), with actual local images/labels and both lists/YAML for that one head. Main stages 36,060 training images and 2,520 validation images, comprising 77,160 files for one head. For fast, pass --train-parent-ids /tmp/fast-train-parent-ids.json containing B's selected 1,000 eligible training parent IDs, or equivalent train_parent_ids argument; active validation always uses all 420 official IDs. Existing job IDs and checkpoints retain their original dataset identity. A changed staged index requires a new job ID. Exact optimizer resume requires the identical staged index. B owns adoption and any checkpoint warm start.

Every payload is streamed once from its exact approved shard path, hashed, and atomically published on local SSD. Original source split builds input paths; active assignment builds output paths. Reserve stays excluded. lineage.jsonl records original/source path, parent ID, local relative path and hashes. Copy failure raises structured StagingFileError and leaves staging_failure.json; no scanner skip or derived repair is performed. Optional approved derived label overlay requires --label-overlay and --label-overlay-sha256, schema modular-approved-label-overlay-v1/statusAPPROVED, matching source_approval_sha256 and parent_split_sha256, files keyed original absolute label path with source_sha256, derived_path, derived_sha256. Original bytes are rechecked and both original/derived identities preserved. Image overlays are rejected. Corruption QA owns diagnosis and repair approval. Cache restore/persistence stays with B.

Measured local fixture /private/tmp/mod-label-pilot-d-shard used 120 actual RGB images and 120 label files, totalling 33,351,725 bytes. One worker took 0.1173 seconds to copy and 16 workers took 0.04485 seconds. These are warm local-host timings, no cloud throughput/ETA inference. All 240 destination hashes and 120 PNG decodes passed. 239 files were reused and one damaged local copy restored; fast/main same validation IDs; protected reserve omitted; structured wrong-SHA error and pinned derived-label lineage PASS. Evidence /Users/vikkash/.codex/worktrees/mod-v0-training/reality-check-hack/docs/team/modular/lanes/V0/evidence/ssd-staging-local-probe.json. All 17 existing regression checks passed. No active B node touched, no CPU/GPU worker spawned, no tar built. Inspected rc-data root, approved run root and datasets root contained individual shard trees/snapshots, no relevant bulk archive; f-source-compact.tar is unrelated. A full shared tar build needs B agreement before any work.

POSE V1 SCANNER PASS at02:04UTC. Exactly120releasedpairs (54train/66val) passed unchanged Ultralytics8.4.216 verify_image_label parser with keypoint=True,num_cls4,nkpt18,ndim3,single_clsFalse:120found,0missing,0empty,0corrupt,no warnings. All240payloadhashes matched source manifest and remained unchanged after scan. Receipt /Users/vikkash/.codex/worktrees/mod-seat-labels/reality-check-hack/docs/team/modular/lanes/POSE_V1/evidence/pinned-scanner-8.4.216.json SHAf1f15bb0dc898864a8108f536d8fd6b809b2ece3ff08bd4d055513acd3d46824. Exact parser nodes extracted unchanged from pinned wheel because existing local environment lacks torchvision package metadata; realNumPy/Pillow, allPNG. No repair required. This audit covers only the120physical-support18-pointrelease.
