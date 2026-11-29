# V0 training and label completion

## Current handoff — 02:04 UTC

- **A label wave complete.** All 497 shards, 12,425 parents and 74,550 images certified. Release `rc-data:/frames/labels-corrected-wave-20261129a/certifications/final-20261129T0159/production_approval.json`, SHA256 `b05166f91e8d8b0ae7d26983f2b179a7db95bf64515d84c22b68094f4892ab41`. See `data/mod-label-wave@0eaa4cd` for final split, coverage and independent verification. A used eight missing-only renders after one late payload appeared.
- **B fast/main split delivered.** On its frozen 68,400-image cutoff, 36,060 train, 2,520 active validation and 29,820 protected reserve. The deterministic parent manifest SHA256 is `562425888889dda8fe05c43efe29d0d993a473ac02b19f54cb1a9299649c801f`. Active validation contains all 71 task IDs. Zero protected original validation parents are eligible for training.
- **Pose v1 data released.** `rc-pose-support-v1:/datasets/support-pose-v1-20261129a/data.yaml`, 54 train/66 validation, all 120 images byte-identical to their source. Four host classes, 18 ordered keypoint slots including physical post, bearing, washer and nut anchors. Release SHA256 `9090517fd723184470756d7266ab2edd1108dbc81bc2456618a41a31d8ed98b1`, last validation call `fc-01M8JFZQEQ63AR99B5PEHER1J3`. The pinned Ultralytics 8.4.216 label-verification functions accepted all 120 v1 RGB/label pairs with 0 corrupt/missing/empty and 487 host rows. No v1 repair required. `data/mod-seat-labels@f4ddeef` contains the parser receipt, schema and visible-case evidence. Local full repo checks passed, 283 tests/10 skips.
- **SSD staging delivered.** `learning/mod-v0-training@68f08fc` has the per-head staging CLI, exact parent split, hashes, per-file lineage and approved derived-label overlay support. Passed 240-file real-data local copy/hash/repair checks. B owns integration, on-node throughput, caches and model runs. Separate QA owns the reported legacy pose scanner failures; the 120-pair v1 receipt covers the new schema only.
- **Redundant v0 app closed.** The original failed smoke and cancelled-manager logs are preserved under `evidence/red-call-0130/` and the terminal receipts under `evidence/closure/`. `ap-MREEO7vMfVGV2hqYWJ6bHP` stopped with zero containers, and no full training job ran in it. B is the sole production-training owner. No submission was made.

## Dispatch 2026-11-29T01:21:07.855713+00:00

Task V0, core coordination for Vikkash. Input revision e1648d03cbc4a7f2064ee17f354805fed6b4633a. Two worker agents assigned, one for training and one for existing A recovery. Owner of this file is V0 coordinator. Acceptance requires actual epoch metrics, durable call IDs, independently verified outputs and final A receipts.

Handoff reports 10,050 corrected production images approved, with 6,486 train and 3,564 validation. The v0 worker is selecting whole parent groups for its independent smoke and training subset. Its cap is $65 within B's $350. No v0 GPU launch or measured mAP verified at dispatch.

Existing A recovery supplied by parent: app ap-hCmcQtjNzSPOdrAYctozrK, call fc-01M8JDQSM33QPH2GWM2R375KFG. Last parent watermark 357/497 committed. Worker verifying provider status under A's $100 inclusive cap.

## 01:22:14 UTC — Admission and spend verified

First10k source receipt independently hashed to cac77545e8f3e954c68613a8cecf5ec26afe076c3b3bf85adc442d7e8b41f6e0, with 67 distinct approved shard paths, 1,675 parents and 17 task IDs. Trainer branch learning/mod-v0-training at e1648d0 passed 13 baseline tests. A worker observed 217/357 committed audits at 01:21:52, 32,550 images and zero failures. Estimated audit completion 01:28–01:29 UTC, followed by the 140 missing renders. Current Modal November workspace metered $26.56, billed $0. Adding the full gross $1,040 lane allocation to current metered gives a conservative $1,066.56 against $1,200. V0 is already included in lane B. No allocation change requested.

## 01:23:45 UTC — Durable v0 manager dispatched

01:23:30 UTC. Deployed rc-modular-perception-training-v0, manager fc-01M8JECV503RG2DV655CS288WA. Durable state rc-data:/training-watchers/v0-20261129a/state.json. Production freeze targets at least 3,000 images and smoke at least 300, requiring tray, fixture, visible landmarks and both parent splits. Planned segment 20 epochs batch16, pose 30 epochs batch32, each 1×H100/16 CPU/64 GiB, AMP 640. Separate locked v0 ledger reserves $35.3814 including $5 build/storage. Each model has its own one-epoch smoke gate and early/final exports. GPU child receipts, measured throughput and mAP pending.

## 01:24:37 UTC — Provider IDs and first metric estimate

Verified deployed app ap-MREEO7vMfVGV2hqYWJ6bHP stayed active after launcher termination. V0 production freeze child fc-01M8JED21SQHQ0Q8K78CJH3QGX. First mAP estimate 01:29–01:33 UTC, conditional on Volume I/O and H100 scheduling. A reached 275 independently audited shards / 41,250 images, zero failures at 01:24:20. Historical A milestone commit 966930b. Canonical 14-anchor geometry and a held-out production wrist image retrieved for primary loader verification.

## 01:27:14 UTC — Stage 1 evaluation prepared

Stage 1 requires the entire certified snapshot: 6,486 train + 3,564 held out. V0 bootstrap is a separate milestone. Deployed heldout evaluator from eval/mod-v0-validation @ 3a51cf2, bounded to one L4, 8 CPU, 16 GiB, 1,200s invocation, 300s startup and zero retries. Two calls maximum planned ($3 combined reservation requested). It reports per-class mask P/R, AP50, AP50–95, GT counts, and visible bore/hex/tray seat localisation AP and PCK at 5/10 original-image pixels with misses and GT counts. Unrepresented classes are unsupported. All 12 hex-M24 goal tasks are held out; that seat can appear as a labelled landmark in training. No dedicated landmark for washer-on-bolt goals. Latest B state WAITING_INDEPENDENT_GATES at 01:25; full pair not yet verified running. Full-stage metrics await trained models.

## 01:27:28 UTC — Smoke and production freezes now overlap

Old manager was canceled before it launched any smoke. Deployed continuation fc-01M8JEJ9WG4KABH4BBKVMPZVPT reuses production freeze fc-01M8JED21SQHQ0Q8K78CJH3QGX while smoke freeze fc-01M8JEJEZPE8E2FWMPJNWP2H9S proceeds independently. Current state rc-data:/training-watchers/v0-20261129b/state.json. At 01:27 UTC coordinator independently polled both handles with get(timeout=0); both pending, neither reporting cancellation or failure. Smoke GPU handles await certification. V0 reserved $38.6406 including coordinator evaluation; $26.3594 remains.

## 01:28:44 UTC — All previously committed shards passed

At 01:27:57 A verified all 357 original shards, 53,550 images (27,504 train / 26,046 validation), zero failures. Existing coordinator moved to exactly 140 missing render jobs, with 141 live containers including the coordinator at 01:28:27. Expected completion 01:32–01:35 subject to rendering and hashing. Final coverage awaits inventory from all 497.

## 01:28:51 UTC — Both v0 GPU smokes dispatched

Certified smoke 300 images, 50 whole parents, 222 train / 78 held out. Smoke freeze fc-01M8JEJEZPE8E2FWMPJNWP2H9S complete. At 01:28:04 UTC segment smoke fc-01M8JEN4QGDX2XDR2AEDZN3W7T and pose smoke fc-01M8JEN5JCSC66NP6PEETDSA16 dispatched to separate H100s. Each one epoch, 600s function ceiling, 480s subprocess ceiling. Segment batch 16; pose batch 32. First measured metric still pending.

## 01:30:21 UTC — Red manager diagnosed from exact call stderr

Original durable_v0 fc-01M8JECV503RG2DV655CS288WA was explicitly cancelled at 01:26:23 to let the smoke certification run in parallel with the production freeze. Exact function fu-iGaMuA6UcWBegB5fKPt8YO, container ta-01M8JECVD4R7YGRKVKS5AD1DVR. At 01:26:25 the waiting call.get() raised modal.exception.ClientClosed: 47955026456464. Provider get() returned RemoteError: Function call was cancelled by user or a failure. The operator timestamp and exact traceback distinguish this cancellation. Both short launcher apps returned zero log entries on all/stderr/system. Replacement manager fc-01M8JEJ9WG4KABH4BBKVMPZVPT pending, smoke freeze terminal success (60.9812s); both H100 smoke handles pending at 01:30. Production freeze remained pending after original manager cancellation. Exact last 20 entries per query, full multiline trace and provider status: evidence/red-call-0130/. No duplicate GPU invocation or budget increase. Definitive post-five-minute check of the new manager follows 01:31:29.

## 01:30:45 UTC — FIRST MEASURED v0 mAP — 01:29:27 UTC

Real one-epoch pose smoke, 78 held-out images / 78 fixture instances. Provider validation row: box precision 0.00995, recall 0.141, metrics/mAP50(B) 0.00160, metrics/mAP50-95(B) 0.000264; pose precision and recall 0, metrics/mAP50(P) 0, metrics/mAP50-95(P) 0. Actual 7/7 training batches, 7.72 GiB reported on H100. These are smoke metrics, not the 3,000-image checkpoint, per-seat metrics, or Stage 1 evidence. Source: deployed app ap-MREEO7vMfVGV2hqYWJ6bHP, pose fc-01M8JEN5JCSC66NP6PEETDSA16. Worker is reading full-precision metrics.json. Cancelled manager error log exact-function+call SHA256 66d414f332c74b1fd419bb8e324ea6fc1a87eadad32f6ef76ddea084603b88f6.

## 01:31:12 UTC — Pose metrics receipt and acceptance still pending

Container ta-01M8JENK41289ZHXEK8JJMSSQR yielded metrics/mAP50(B)=0.0016, metrics/mAP50-95(B)=0.00026, metrics/mAP50(P)=0.0 and metrics/mAP50-95(P)=0.0. Epoch 23.1454s, elapsed 31.0005s, peak allocated 7.3613 GiB, last checkpoint sha256 dd85371f01fad49fdbc8620c2814dee74bc7c6fee57e65bddca3ed526726df10. The trainer has not yet shown an actual optimizer step: rank0 update proof missing on inspection. Validation scores are measured; smoke PASS and trained weights remain unverified.

## 01:31:46 UTC — Five-minute continuity verified

At 01:31:30 UTC the same replacement manager fc-01M8JEJ9WG4KABH4BBKVMPZVPT remained nonterminal more than five minutes after spawn. Its graph includes successful smoke certification and both GPU children. The original production freeze and A root were also live. See evidence/red-call-0130/continuity-0131.json for directly polled provider results. Exact matching --function fu-iGaMuA6UcWBegB5fKPt8YO --function-call fc-01M8JECV503RG2DV655CS288WA query reproduces the saved stderr byte-for-byte, including the old input in-01M8JECV59DKP1P66H78M16500 cancellation and ClientClosed. Replacement input is in-01M8JEJ9WPSG2R43E14E25NCD6.

## 01:33:17 UTC — FIRST SEGMENTATION mAP — 01:33:06 UTC

Actual one-epoch segmentation smoke on 78 validation images / 266 labelled instances: metrics/precision(B)=0.0229, metrics/recall(B)=0.482, metrics/mAP50(B)=0.0315, metrics/mAP50-95(B)=0.0173; metrics/precision(M)=0.0227, metrics/recall(M)=0.485, metrics/mAP50(M)=0.0319, metrics/mAP50-95(M)=0.0157 (provider display rounding). Source: segment smoke fc-01M8JEN4QGDX2XDR2AEDZN3W7T, deployed app ap-MREEO7vMfVGV2hqYWJ6bHP. Receipt for full-scale launch awaits optimizer/commit proof.

## 01:35:00 UTC — Pose failed its required update proof

Distinct from the old manager cancellation: pose smoke fc-01M8JEN5JCSC66NP6PEETDSA16 measured an epoch but failed at train.py:210 at 01:31:32 UTC with RuntimeError: No actual forward/backward/update evidence for ranks [0]. The wrapper reported CalledProcessError at 01:31:56. The checkpoint is ineligible. Worker is preparing a bounded new pose-only smoke with lower AMP scaler; original segmentation head remains independent. Reserved total $46.0286/$65 after booking two additional cold starts per full-training head; $18.9714 headroom before pose retry. Deployed future full wrapper 21,600s outer ceiling, retries=2, one 5,280s cumulative admission across attempts, persisted exact-epoch hash resume and watchdog. No full-run launch claimed yet.

## 01:35:20 UTC — A recovery root failed on rc-data commit

FunctionCall.get on fc-01M8JDQSM33QPH2GWM2R375KFG returned modal.exception.DataLossError: failed to publish commit to server, from recover_wave line185 / publish_progress / vol.commit. Last certified progress 359/497. Independent children may finish; A is waiting for terminal child states and reconciling existing committed payloads before any missing-only resume. Separate first10k approval remains available. A estimates a repeat verification reservation up to $15.73 if required, moving its $73.19 cumulative conservative allocation to $88.92 within $100; further missing renders must also fit before dispatch.

## 01:36:30 UTC — Both first smokes measured but failed update proof

Seg failed the same actual rank0 optimizer-update gate at 01:35:20. Six mask classes had validation GT in that smoke: bolt_m16x50 AP50/AP50–95 .0355/.0142, bolt_m30x100 .0316/.0179, washer_m12 .00997/.00311, washer_m16 .0605/.0314, washer_m20 .00113/.000678, fixture .0529/.027. Remaining classes unsupported on this smoke. Pose-only durable retry manager fc-01M8JF2VHYFMZPPAS5WRDM156B at 01:35:31; lower initial AMP loss scale 64. $49.2214/$65 reserved incl evaluation. Both first smoke scores are validation observations from failed optimizer gates. No full checkpoint can be promoted from these calls.

## 01:37:25 UTC — Bootstrap production freeze is copying

At 01:37 a read-only check in original freeze container ta-01M8JED2B5X24MTYBA18K3QH7R showed shard validation finished and the unique partial snapshot advanced from 4,317 to 4,741 files across consecutive counts. Rough target 12,002 before snapshot hashing and Volume commit. Original call remains in use. No restart.

## 01:37:54 UTC — 488/497 committed after failed A root recovered

01:37:13 fresh independent mount saw 488 manifests. Original 357 match their audit hashes. All 140 child calls terminal: 99 succeeded and 41 failed. Of the 41, 32 left visible completed payloads requiring fresh checksum verification; only 9 shard payloads were absent. Proposed continuation reuses 357+99 receipts, audits 32 and renders exactly 9, with bounded metadata commits and three reserved attempts per new render. Conservative incremental reserve up to $7, projected A <=$80.19/$100; first10k unchanged.

## 01:38:19 UTC — First verified optimizer update on H100

Pose smoke retry fc-01M8JF353PF6JBQE1QFC01KY6K, container ta-01M8JF3M6N65X76C2KS97SC8MR. Actual 1 optimizer update verified in rank0 proof: finite gradient_abs_max 11704, parameter_delta_abs_max 0.00200045109, loss 757.54016, zero scaled overflows, proof at 17.112s. AMP retained, initial scale 64. All four held-out box/pose AP50 and AP50–95 values zero at this one epoch. Seg retry manager fc-01M8JF61T3JW38232PWYD3TCSB started after original seg call terminated. V0 reserved $52.4142/$65 including eval and cold starts, $12.5858 left. Wrapper durability and full launches pending.

## 01:39:07 UTC — Superseding sole-app handoff

Only app rc-modular-perception-training-b may launch real full segment and pose, one H100 each, AMP 640, 30–50 epochs on ALL certified images at freeze. V0 worker is preventing auto-launch and preserving receipts before safe shutdown. No 300/3,000/10,050 subset satisfies current v0. Local verification input available now: /private/tmp/labels-reusable-receipts.json (456 verified prior/child receipts), /private/tmp/labels-visible-inventory.json (488 independently visible, 32 pending full re-audit, 9 missing). A is publishing the immutable B-consumable approval. Stable failure evidence in this lane: evidence/red-call-0130/fc-01M8JECV503RG2DV655CS288WA-stderr.txt — durable_v0 fu-iGaMuA6UcWBegB5fKPt8YO, call fc-01M8JECV503RG2DV655CS288WA, TERMINATED by deliberate cancellation; evidence/red-call-0130/failed-pose-call-last20.txt — pose_smoke fu-V3bCSKoIiaNcnN3HvHVDVB, call fc-01M8JEN5JCSC66NP6PEETDSA16, FAILURE missing optimizer-step proof. Each file is the provider last 20 log entries, preserving multiline tracebacks.

## 01:39:31 UTC — Stable B handoff, 68,400 source images verified

Integration worktree docs/team/modular/lanes/V0/evidence/verified-shard-receipts-456.json (SHA256 6294894620d03bbaef6a9156d7bbedbc0e6c010aac2acda18fb1c93a6606e105). Coordinator independently checked all 456 manifest digests against fresh Volume visibility, all 11,400 parent IDs unique, all 68,400 images accounted: 36,060 train, 32,340 val. This is the verified cutoff inventory; A is publishing its production approval at a fresh immutable path. As of this handoff 32 additional visible payloads still need audit, 9 absent. Secondary app trainers v0-20261129a-segment and v0-20261129a-pose NEVER SPAWNED, all auto-full dispatch managers stopped. Both AMP64 smoke handles and unique 3k freeze preserved pending receipt collection.

## 01:39:50 UTC — A production approval for B

Stable local /Users/vikkash/.codex/worktrees/mod-label-wave/reality-check-hack/docs/team/modular/lanes/A/evidence/production-approval-certified456-20261129T0139.json. Cloud rc-data:/frames/labels-corrected-wave-20261129a/certifications/production-approval-certified456-20261129T0139.json, upload initiated, independent readback pending. SHA256 9fbdeafd07f2a88e18de41bae24dcdf1ab910a7e922ce6f539c06f00c673c4bd. Exact 456 certified shards/68,400 images, 6,010 train + 5,390 validation parents.

## 01:39:57 UTC — Use local approval now; rc-data layer ceiling confirmed

A metadata upload returned provider error: too many layers in volume. Please wait and retry. Local production approval is durable and hash-verified. B should bundle that exact small approval in its deployed image, verify SHA on startup and consume existing immutable rc-data shard bytes; cloud certificate URI remains pending. A is doing bounded metadata-only retry, no duplicate data copy.

## 01:42:25 UTC — Parent confirms B received launch inputs

B has the 68,400-image immutable receipt, ten-overlay PASS and launch authority. This lane is winding down its earlier dispatches and finishing A. No full model was ever spawned in secondary v0 app. Superseded 3k freeze cancelled after confirming its unique partial copy is unnecessary for B. The old eval-only app, ap-0Ss9JgPQ03lpJoDUr1SVt2, had zero containers, zero evaluation calls and was stopped. Pose AMP64 retry received terminal runtime PASS with verified update. Its epoch receipt records five nonfinite validation losses and all box/keypoint AP values zero. Original and retry smoke receipts are preserved separately.

## 01:43:38 UTC — Redundant v0 app shut down; no full jobs spawned

Both initial smokes and both AMP64 retries have terminal receipts in evidence/closure/. Pose retry PASS (one proven update, AP zero, five validation loss fields undefined); seg retry fc-01M8JF68WK49H6ENZ0YWJT3N2J failed before model training with DataLossError: failed to publish commit to server. App stop issued 01:43; provider showed stopping/1 terminating container at 01:43:26; separate eval-only app stopped/0. Final ledger verified $52.4152 reserved of $65, including unlaunched full jobs, exports, cold starts and $3 unused evaluation allowance. This is not metered spend. No extra v0 work is launching.

## 01:44:03 UTC — Final A storage path contingency

rc-data rejected even the small certification upload with too many layers after >9 minutes. A is completing 32 read-only payload audits and retrying metadata when readers exit. If write saturation persists, the 9 genuinely missing shards may use an isolated output volume within A’s existing reservation, with each backing volume explicit in the final receipt. Existing B cutoff, all other rc-data paths and the completed 488 payloads remain intact. A can later copy those nine immutable payloads to rc-data if needed, without rerendering.

## 01:44:39 UTC — Shutdown verified

ap-MREEO7vMfVGV2hqYWJ6bHP STOPPED at 01:43:54 UTC with 0 tasks and 0 remaining v0 containers. No secondary full training calls. $31.2088 of the historical $52.4152 reservation was assigned to two never-launched full heads, their cold starts and four never-launched exports. The remainder $21.2064 includes the unused $3 evaluation reservation, plus build/storage and attempted jobs. Gross reservations retained for audit; actual charges are not isolated.

## Revised active validation — immediate split decision

Across the 456 certified shard receipts, **zero validation parents can move into training** while preserving the office and held-out-combination exclusions. I cross-checked each shard’s actual room, split counts and released task split. Eligible train remains 6,010 parents / 36,060 images. Current 5,390 val parents consist of 2,040 office-only (12,240 images), 2,537 combo-only (15,222 images), and 813 held out by both (4,878 images). Selecting 420 whole parents for active validation yields 2,520 images; remaining 4,970 protected parents / 29,820 images are reserved. Never promote reserve to train. Deterministic stratified parent manifest and hash follow.

## 01:46:50 UTC — A audited 488/497; rc-data accepts writes again

All 32 recovered-but-unconfirmed payloads passed independent audit. 488 certified shards = 73,200 images. At 01:46:35 a fresh tiny metadata upload succeeded. A will render only the 9 missing on rc-data with at most three simultaneous writers, reusing all 488 completed receipts. Existing B input remains its 456-shard cutoff.

## 01:47:31 UTC — Pose v1 physical support labels in progress

Isolated mod-seat-labels writer will keep the legacy 14 fixture landmarks and add host-specific bolt tip/post entry, bolt bearing below the head, nut upper-face centre and washer upper-face centre in a separate 18-slot pose_support schema. Current/goal capture records class, instance, orientation, world/local geometry and visibility. There is no separate post primitive in the inspected fixture; actual standing bolts supply posts. A reserved up to $1 for the first bounded production relabel, bringing projected A envelope to $81.1018/$100. Genuine visible cases, class/split counts and label IDs are required before release to B; no dedicated v0 training app.

## 01:48:03 UTC — Final nine repair dispatched; seat budget booked

A deployed repair ap-ZnRwIeyw3C88miARMXEVOo, root call fc-01M8JFRJR7BJF1GTHKNQZGXYTZ at 01:47:23 UTC, reuses 488 receipts and admits only 9 renders (3 concurrent), 1,800s, retries=2. First 456 certificate subsequently completed rc-data round-trip hash verification. Seat new batch $1 actually booked in A locked ledger, receipt mod-label-wave/docs/team/modular/lanes/A/evidence/seat-v1-budget-receipt.json. Combined conservative $81.1018/$100.

## Active parent split delivered

Immutable manifest /Users/vikkash/.codex/worktrees/mod-v0-training/reality-check-hack/docs/team/modular/lanes/V0/evidence/parent-split-certified68400-val2520-v1.json, SHA256 562425888889dda8fe05c43efe29d0d993a473ac02b19f54cb1a9299649c801f. The active set is 6,010 train parents/36,060 images and 420 validation parents/2,520 images. Exclude the remaining 4,970 protected parents/29,820 images from both train and active validation. Validation represents all 71 tasks, 131 protected task×room strata, and 223 office, 61 real-cell, 68 workshop, 68 industrial-bay parents. Protected categories in active validation are 159 office-only, 197 combo-only, 64 both. Use parents[parent_id] to assign each complete six-view scene; load original source path/split, never derive a file path from the new active assignment. Guard is training/modular_perception/parent_split.py::assign_parent on learning/mod-v0-training. All 11,400 guarded parents checked, all 420 attempts to inject active protected parents into train rejected; repeated manifest reproduced byte-for-byte. Use the same hash on fast and main jobs.

## 01:51:33 UTC — Fresh pose v1 production relabel launched

Call fc-01M8JFZQEQ63AR99B5PEHER1J3 (rc-physical-support-labels-v1) uses one CPU worker, 2 cores/4 GiB and rc-pose-support-v1 output, within the booked $1. Selected 20 verified source parents = 9 train/11 active validation, 120 current/goal images under parent split SHA256 562425888889dda8fe05c43efe29d0d993a473ac02b19f54cb1a9299649c801f. Requested coverage includes washer-on-bolt, nut pocket and sequential washer task. Each frame will be checked for actual RGB and geometry lineage before labels are released. Four classes and 18 named keypoint slots; 11 focused tests passed.

## 01:54:31 UTC — A WAVE COMPLETE — 497/497

Durable repair fc-01M8JFRJR7BJF1GTHKNQZGXYTZ completed successfully at 01:53:27 UTC. Exactly 497 shards, 12,425 parents and 74,550 images (40,008 train / 34,542 val), failures []. Independent terminal get verified 01:54:15. Source rc-data:/frames/labels-corrected-wave-20261129a/final.json. Worker is recording final immutable approval, coverage and parent mapping. No additional render jobs. B continues to use its existing selected input cutoff.

## Pose v1 production batch finished — B handoff

rc-pose-support-v1:/datasets/support-pose-v1-20261129a/data.yaml (mount this volume at /pose-data). Deployed CPU relabel fc-01M8JFZQEQ63AR99B5PEHER1J3 returned success, 4 shards/20 parents/120 images, 54 train and 66 active-val. New schema 4 host classes, 18 keypoint slots. Visible train/val counts: physical bolt tip 17/22, under-head bearing 11/20, nut top centre 75/66, washer top centre 54/44. All 4 shard validators passed. No GPU job or smoke launched. B owns v1 training integration, separate head or compatible 18-point model schema. First 30/30 regenerated RGB hash identities independently verified and overlay reviewed; complete batch readback and final SHA follow.

## 01:56:48 UTC — B SSD coordination

V0 has not found a matching ready-made archive. The local f-source-compact.tar was inspected; it contains a single imitation episode and cannot serve the 456-shard split. B current source builds lists in /tmp with RGB paths into rc-data and uses an independent choose_parents selector. B notified to apply the exact 56242588… active map and local RGB paths in new jobs. V0 is implementing a bounded-concurrency, head-specific local SSD copy helper without launching compute. If B wants a measured on-node probe, it may nominate an existing node for <=24 active images. No shared archive reconstruction initiated.

## 01:57:20 UTC — Pose v1 production release verified

All 120 regenerated RGB frames are byte-identical to their approved sources, including exact camera/pose geometry checked within 1e-7 m. All four shard validators and separate Volume readback passed. Final SHA256 9090517fd723184470756d7266ab2edd1108dbc81bc2456618a41a31d8ed98b1 for rc-pose-support-v1:/datasets/support-pose-v1-20261129a/release.json; YAML in same directory. Same durable call terminal success at +5 minutes, 146.536s, no retry. Code and visual samples at data/mod-seat-labels @f40417f. B received the 18-point, four-class release; this is labelled input for v1.

## 01:58:14 UTC — Seat-label repository check recovered and passed

Found an existing local Python environment with NumPy 2.4.6 and OpenCV 4.13.0. Reran make check on shipped mod-seat-labels worktree: 283 tests, OK (10 skipped), LOCAL CHECKS PASSED. The previous Homebrew OpenCV import failure is resolved via this interpreter; no dependency install or code change. Exact output /private/tmp/v0-seat-full-check-verified.log.

## Pose scanner failures and staging lineage

Separate label QA owns the source of the reported ~5% scanner failures. V0 will retain, for each staged file, original source path, parent ID, local relative path, and expected/observed SHA; staging_failure.json preserves the offending file. No silent exclusions. Proposed derived-repair exchange for QA and B: schema modular-approved-label-overlay-v1, status APPROVED, source_approval_sha256, parent_split_sha256, files keyed by ORIGINAL_ABS_LABEL_PATH with source_sha256, derived_path, derived_sha256. Require a pinned overlay manifest SHA. Overlays may only replace label bytes, with verified original hash; source and original RGB stay immutable. B owns Ultralytics cache restore/persist. V1 will be assessed once QA identifies the actual parser cause.

## 02:01:16 UTC — Final A immutable release independently read back

rc-data:/frames/labels-corrected-wave-20261129a/certifications/final-20261129T0159/production_approval.json SHA256 b05166f91e8d8b0ae7d26983f2b179a7db95bf64515d84c22b68094f4892ab41. Parent map e2f28e708b157945e625d2e045f70ee71bf0cf27ce2a7e8a8172f47ed37c8366. All published files passed fresh hash readback at 02:00:39. All 14 categories visible in both splits and all 14 fixture landmarks visible in train. Six small nut/washer classes are train distractors only. Observed fixture centre x 0.5340–0.6540m, y -0.0510–0.0690m, yaw -2.0071 to -1.1345rad. Final root terminal success rechecked +357s, zero active/queued work. Original first10k and B starting cutoff retained.

## 02:02:31 UTC — SSD staging helper delivered to B

learning/mod-v0-training @68f08fc, training/modular_perception/ssd_staging.py. Pins approval 9fbdeafd… and 420-parent map 56242588…, reads only the requested head, stages PNG/label pairs into node-local storage with per-file SHA, excludes reserve and emits per-file source/parent lineage. Full panel: 77,160 files per head. Optional approved derived label overlay requires separate pinned digest; scanner QA owns actual changes, B owns cache. No matching shared tar in inspected locations. Actual local functional probe: 120 PNG + 120 labels (33.35 MB), 240 hashes and 120 decodes passed; warm local copy 0.1173s with one worker and 0.04485s with 16. These timings do not estimate Modal read speed. No active node touched, archive builder or extra GPU launched. Exact integration command in B lane.
