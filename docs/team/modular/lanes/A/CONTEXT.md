# A — MOD-LABEL

Task MOD-LABEL; input a5d812c247e9dd159aba339d7578d69693b02e86; branch data/mod-label-wave.
Owned paths: this lane file, rc-modal/rc_modal.py CPU orchestration, data_pipeline/modular_perception and focused validation.
Expected artifact: corrected 25-scene pilot followed by bounded 497-shard labelled render wave on rc-data, plus eligible snapshot inputs for B.
Acceptance: exact hash verification, six images per parent, unique parents, office only validation and non-office training, >=10k valid image allowlist including validation.

Status: inspecting corrected sources and available CPU execution environment. No new cloud app submitted. Old label-pilot-20261129b and all earlier outputs excluded.
Budget: additional Modal ceiling $90 including retries and CPU/RAM/storage. No GPU training authorised for this lane.

## Corrected pilot submitted — 00:55 UTC
Run `labels-corrected-pilot-20261129c`, one 25-seed shard, rc-data; log `/private/tmp/mod-label-pilot-c.log`. Detached remote coordinator survives local client exit. Source uses original organiser engine from `/Users/vikkash/.codex/worktrees/modular-integration/reality-check-hack/.local/contestant-pack`, marker pinned 60b22acaa2deda6b93b18d8af04e178f62a7c561.
Local admission regression tests: 3 PASS; old-run paths, duplicate parents and missing validation rejected. Corrected renderer retains non-office train split; office maps to val. Production not yet approved.

## B interface agreement
Accepted B's `modular-production-approval-v1` schema. Production will publish `/data/frames/RUN/production_approval.json` only after pilot passes and >=10k fully hash-verified production images include both train and val. It will include status APPROVED, production_run_id, run_root, label_writer_sha256, participant_revision and exact completed shard paths/manifest hashes. Whole-shard overshoot preserves parents. `eligible-10k.json` is immutable at threshold; `progress.json` advances; no output from any earlier run is admitted. B should independently reverify before snapshot copying.

Pilot c app `ap-lS5oG9l34gJbvcFbRQmihG` failed during remote module import before rendering: local source pack preflight incorrectly ran in the container. Corrected preflight to `modal.is_local()`; retry uses fresh run `labels-corrected-pilot-20261129d`. No pilot c images admitted.
Pilot d app: `ap-zkpbh4gsFNuhSDgFHTNgdM`. Remote coordinator and shard mounted and running, no geometry result yet. Full-wave worst-case CPU/RAM timeout reservation is $15.73; coordinator < $0.05; additional $25 reserved for storage/startup/validation, total < $41 plus pilot/retry. Using official rates B checked: CPU $0.0000131/core/s, RAM $0.00000222/GiB/s, Volume $0.09/GiB/month. No automatic retries. Storage budget assumes 24-hour retention and will be updated from measured pilot bytes; no indefinite storage expense claim.

## Offline verification
`/Users/vikkash/Downloads/reality-check-practice/engine/.venv/bin/python -m unittest training.modular_perception.test_labels data_pipeline.modular_perception.test_eligibility`: 7 PASS. Python compile of CPU orchestrator and admission module: PASS.
Runtime safeguards: two CPU and 4 GiB RAM per render worker; 900s hard timeout, retries=0, scaledown=2s, max_containers=500; remote coordinator one CPU/2 GiB/2400s. Actual concurrent service capacity is not assumed; observe scheduling during wave. 71 tasks ×7 shards ×25 seeds=12,425 unique parents and74,550 current+goal camera images. No new model training.

## Corrected pilot PASS — 00:58 UTC
App `ap-zkpbh4gsFNuhSDgFHTNgdM` completed:25 parents,150 images,108 train and42 val. Office7 parents exclusively val; workshop10,real_cell5,industrial_bay3 all train.754 shard file hashes verified both cloud and downloaded local.20 overlay frames visually inspected: fixture masks, part overlays and landmark projection align across current/goal and all three cameras. Maximum reprojection error5.68e-14px. Render52.07s on2 CPUs. Validation evidence `evidence/pilot-validation.json` and `evidence/pilot-progress.json`.
Label writer SHA256 `88bca495bb5c63815d0932ea5275ac85b7bea18cefd7f6395cc52392c2f19b6a`; organiser engine source hash `3d0ceb2d7066a440cd552aa0897c9b84b25a1fa9472e963eb194f394b2640631`.

Production submission now:run `labels-corrected-wave-20261129a`;497 shards/12,425 parents/74,550 images,seed_base100000,25 seeds/shard,7 shards per71 tasks. Sole allowed production root `/data/frames/labels-corrected-wave-20261129a`. Pilot d is certification evidence only and is excluded from production training.

## Detached production RUNNING — 00:58:17 UTC
Active app `ap-AnAGh7Q3pLG8Z2ItIQDxIc` ([Modal](https://modal.com/apps/vikkash27/main/ap-AnAGh7Q3pLG8Z2ItIQDxIc)); source64a1a47,local client session11829. Remote coordinator owns497 calls; source is detached and no local process is required for workers to survive.
Shard layout: `/data/frames/labels-corrected-wave-20261129a/eval/TASK/SEED0:07d/`; task order from `configs/modular_coverage/packs/coverage/tasks.txt`; seed0=100000+10000*task_index+25*shard_index. Immutable source allowlist for B will be `/data/frames/labels-corrected-wave-20261129a/production_approval.json`; currently pending >=10k successful images including validation. Progress `/data/frames/labels-corrected-wave-20261129a/progress.json`; immutable threshold evidence `eligible-10k.json`; final `final.json`.
Monitor: `tail -20 /private/tmp/mod-label-wave-a.log`; `modal volume get rc-data /frames/labels-corrected-wave-20261129a/progress.json /private/tmp/mod-label-wave-progress.json --force`; `modal app list --json`.
Pilot disk84,220,751bytes implies38.98 GiB production,~$0.117 for24h storage. Measured render cost projection497*52.07/3600*$0.1266≈$0.91 before startup/verification; hard render timeout reservation$15.73,coordination<$0.05,plus$25 storage/startup/validation reserve. Additional $90 ceiling retained. Pilot/retry costs not separately invoiced; metered workspace billing is shared/lagged,so report estimates rather than claiming exact spend.
ETA from measured52s/shard:~2–5min if >=200 workers become available; capacity unverified,hard worker timeout15min and coordinator40min. Failure monitoring active; retries0.
Observed service state00:58:35 UTC:160 active tasks; app ephemeral(detached). Requested max500 is a cap, not a promise of concurrent capacity. Milestone branch successfully pushed to origin at115e978. Production approval remains pending hash-verified >=10k including val.

## Recovery active — 01:11 UTC
Coordinator resumed A after original app stopped at01:03:59 with progress19shards/2,850images. Prior assertion that local client lifetime could not affect remote orchestration was too strong: synchronous `.remote()` and its streaming starmap can be cancelled when their caller closes. Investigating historical first exception; shutdown/grace-period errors alone do not identify root cause.
New total A envelope $100 including prior A jobs, under global$1200. Recovery will audit committed manifests from the exact original run, immediately certify >=10k if eligible, preserve every valid completed shard, and enqueue only missing work in a named deployed app via `.spawn()` (durable FunctionCall ID). No model training or paid FLUX Action. v2 accepts only teammate-supplied CosmosTransfer/FLUX restyles after parent/split/geometry audit.

## Original exception identified — 01:13 UTC
Historical logs show the *first* event at01:01:23: `[modal-client] Received a cancellation signal while processing input` on coordinator `fu-xBDnZAg1pM4NhXDaZhCIJD`. Only afterward did map closure raise GeneratorExit, cross-loop ValueError and `aclose(): asynchronous generator is already running`. Later30s grace-period runner failures are shutdown consequences. No renderer/label-data exception preceded cancellation in retained10000-entry log. This supports caller cancellation; generator close was not the originating data failure. Log `/private/tmp/mod-label-wave-cloud-full.log`.
Deployed named app `rc-modular-label-recovery`; root recovery launched via Function.spawn and local launcher exits immediately. Remote audit/recovery child calls also use independent spawn/get, eliminating the previous streaming-map lifetime dependency. Source label writer remains exactly pilot-certified; only CPU orchestration changed. Inventory/quarantine stays under the sole original run; complete manifests are checksum-audited before any missing render starts.
Durable recovery app `ap-hCmcQtjNzSPOdrAYctozrK`, root call `fc-01M8JDQSM33QPH2GWM2R375KFG`, recovery ID `recovery-20261129T0113`. Local spawn launcher exited successfully; deployed app remained active with3tasks on subsequent independent query. Inventory artifact `/data/frames/labels-corrected-wave-20261129a/recoveries/recovery-20261129T0113/inventory.json`. Source/output old run preserved; completed hashes pending new inventory audits. Requested audit concurrency50, render concurrency500, CPUs2/worker; no service quota increase requested.
Conservative inclusive A ledger: original497×900s≤$15.73 + recovery audit497×900s≤$15.73 + missing-render497×900s≤$15.73 + coordinator/pilots<$1 + $25storage/build reserve=$73.19 upper reservation (deliberately double counts audit-vs-missing alternatives); at most$26.81 remains for approved v2 work. Real spent amount not isolated from shared billing. Measured ETA will update after inventory; no guarantee from configured500 cap.

## Inventory found 357 completed shards — 01:12 UTC
Original run contains357committed manifests (53,550candidateimages), although old progress only acknowledged19. Missing140shards (21,000images); no finished shard will be rerendered. Recovery independently checksums all357 in50concurrent CPU audit containers, publishing certificate as soon as67whole shards/10,050images pass with train+val. Missing140will start only after committed audit succeeds. Any failed committed checksum blocks recovery rather than silently regenerating source evidence.

## V2 preparation
`data_pipeline/modular_perception/V2_PLAN.md` scopes a separate additional-seed bank after v1 completion, mined by measured tiny/occluded/truncated geometry groups and later D model-error evidence. `restyles.py` adds strict teammate-only appearance-restyle admission: immutable source and RGB hashes, same training parent/camera, independent review, exact reviewed instance boundaries and <=2px landmarks. This verifies supplied geometry evidence; it does not claim automatic visual alignment from RGB alone. No teammate restyled inputs received and no FLUX/Cosmos API called. Five new admission tests cover held-out exclusion, changed parent, FLUX Action rejection, missing independent reviewer and moved geometry. Total12focusedtestsPASS.
01:15UTC recovery independently audited39shards/5,850images,3,810train/2,040val,no failures. Audit cap50 observed; first10k expected within~1–3min from measured recent throughput. Production missing140not yet queued until all357committed audits pass.

## FIRST 10K APPROVED — 01:16 UTC — B may freeze now
Immutable `/data/frames/labels-corrected-wave-20261129a/production_approval.json` exists and downloaded successfully. SHA256 `cac77545e8f3e954c68613a8cecf5ec26afe076c3b3bf85adc442d7e8b41f6e0`; schema `modular-production-approval-v1`,status APPROVED. Exactly67completed original-run shards,1,675uniqueparents,10,050images:6,486train/3,564val;50,518filehashes independently reverified by recovery. Exact shard paths and manifest hashes are in the certificate, also copied to `evidence/production-approval-first10k.json`. Office is validation only; explicit training tasks retain non-office train; held-out task combinations may also be val. Writer/organiser identity match corrected pilot. No old pilot or outside-run output admitted.
B lane notified by append to its CONTEXT.md. B must perform independent certification/geometry and immutable copy per agreed interface; A does not claim model metrics.
Recovery root `fc-01M8JDQSM33QPH2GWM2R375KFG` remains durable in deployed app `ap-hCmcQtjNzSPOdrAYctozrK`. It continues auditing all357committed shards, then only140missing renders. Do not restart completed work. Progress monitor: `modal app logs ap-hCmcQtjNzSPOdrAYctozrK --tail 20 --timestamps`; Volume progress remains `/frames/labels-corrected-wave-20261129a/progress.json`. At recent~0.6auditedshards/s, audit phase ETA~01:24UTC followed by140missing renders; observed concurrency50 audit. Budget ceiling$100inclusive, conservative reserved$73.19beforev2. Update actual elapsed estimate on closure.


## A continuation verification — 01:22 UTC
Task MOD-LABEL-CONTINUE; input `874d29a28f18d12a8e5657841eb846cde3379c54`; existing branch `data/mod-label-wave`. Owned scope is A evidence/status and recovery monitoring. Acceptance is all 497 original shard paths independently audited, final receipt, parent/split integrity, measured coverage gaps and inclusive budget accounting.

Live durable app `ap-hCmcQtjNzSPOdrAYctozrK` remains deployed with 51 tasks. At 01:21:52 UTC, 217/357 committed shards passed, 32,550 images, 16,464 train and 16,086 val, with no failures. Current phase is `auditing-committed`. The source confirms that any committed audit failure stops missing dispatch. Only the 140 inventory-missing jobs are spawned after the 357 audits pass. Render cap remains 500 with zero automatic retries. No additional render was launched by this continuation.

Recent audit throughput implies audit completion around 01:28–01:29 UTC, then missing renders. This estimate is scheduling-dependent. The first10k immutable certificate is already available to training. Inclusive conservative A reservation remains $73.19 of the $100 ceiling. Shared billing cannot isolate actual A expenditure. Global $1,200 reservation coordination remains with the parent.

Coverage plan is 71 tasks across 11 families, 51 training task combinations and 20 held-out combinations. Widened profile includes all four rooms, fixture XY ±0.06 m and yaw ±25°, camera jitter, lighting and up to three touching clutter objects. Final observed class/seat and image-difficulty coverage remains pending completed-shard inspection.


## Preserved inventory PASS; missing-only renders active — 01:28 UTC
At 01:27:57 UTC all 357 original committed shards passed independent full file checksums, yielding 53,550 images, 27,504 train and 26,046 val, with zero failures. The durable coordinator then dispatched the inventory's 140 missing shards. Live app container count was 141 at 01:28:27 UTC, consistent with 140 render workers and one coordinator; configured cap remains 500. Estimated final render-plus-audit receipt is around 01:32–01:35 UTC, subject to Volume throughput.

Source coverage limits are explicit. Task targets cover bolts M16/M24/M30, nuts M24/M30/M36 and washer M33. Nuts M12/M16/M20 and washers M12/M16/M20 are distractors. Hex M24 placement goals and washer-on-M24-bolt relation are held out from training. All 14 fixture landmarks are labelled in each view. Observed final visibility counts and layout ranges will follow the final receipt.


## Volume commit failure and immutable 68,400-image cutoff — 01:39 UTC
Original durable root `fc-01M8JDQSM33QPH2GWM2R375KFG` ended with `modal.exception.DataLossError: failed to publish commit to server` in `publish_progress` at `vol.commit`; exact traceback is `evidence/recovery-0113-root-traceback.txt`. All 140 independently spawned render calls are terminal, 99 SUCCESS and 41 FAILURE, following 357 successful prior audits. The retained call graph is `evidence/recovery-0113-call-graph.json`.

Fresh independent mount `sb-j0eJX3ATgxwO01StbFSo2B` sees 488/497 manifests, with all 357 prior certified manifest hashes unchanged. Of 131 surviving new payloads, 99 have successful full-audit child receipts and 32 await checksum audit. Nine original shards remain missing. Old recovery lock is absent. Reusable 357+99 receipts deduplicate to 456 shards, 11,400 parents and 68,400 images, 36,060 train and 32,340 val, corresponding to 6,010 train and 5,390 validation parents.

Immutable all-certified cutoff is `evidence/production-approval-certified456-20261129T0139.json`, SHA256 `9fbdeafd07f2a88e18de41bae24dcdf1ab910a7e922ce6f539c06f00c673c4bd`. Cloud URI is `rc-data:/frames/labels-corrected-wave-20261129a/certifications/production-approval-certified456-20261129T0139.json`. Each shard manifest hash is independently matched against the successful audit receipt. Whole source shards preserve parent groups and the source split map. The original first10k certificate remains immutable. This cutoff is all certified at this time; final planned-wave certification will be another immutable revision.


## Storage layer limit; independent audit continuation — 01:40 UTC
The certificate cloud upload is PENDING. Two bounded `modal volume put` attempts returned `too many layers in volume. Please wait and retry.` The stable local 456-shard certificate above is ready for B to include in its deployment image and independently verify against rc-data. Do not report the cloud URI as published until upload and round-trip SHA256 verification pass.

At 01:39:50 UTC, more than five minutes after the root failure, both old `recover_wave` and `render_shard` reported zero running inputs, zero backlog and zero runners. Receipt `evidence/recovery-root-plus5min.json` records this. The independently mounted surviving payloads remain eligible for recovery, and all 357 original audits are retained.

A locked local ledger reserved an additional $6.9118 for 32 read-only checksum audits and at most nine missing renders, each with three 1,800-second attempts, plus coordinator/storage headroom. Inclusive A upper reservation is now $80.1018 of $100. The 32 previously uncertified visible shards were dispatched to independently spawned read-only audit calls, with local durable call IDs. Nine missing renders are waiting for storage publication recovery and the future repaired coordinator.

Future source configuration uses `rc-modular-label-future`, render timeout 1,800 seconds, retries 2, and a 10,800-second coordinator. Metadata publication retries are bounded and batched at ten results. Old deployed recovery used 900 seconds and retries 0. Source has not been deployed yet. Scoped budget/retry regressions passed eight tests, existing label/eligibility/restyle tests passed twelve, and `make check` passed 261 tests with 30 skips using the pinned participant engine. The first default-engine check found missing SafetyBox in the older Downloads engine, then passed with explicit pinned-engine paths.


## All 488 surviving shards certified; nine-shard repair launched — 01:47 UTC
All 32 additional read-only checksum audits returned SUCCESS, producing 488 certified source shards and 73,200 images. The post-audit upload to rc-data succeeded, and the 456-shard immutable certificate was downloaded again with SHA256 `9fbdeafd07f2a88e18de41bae24dcdf1ab910a7e922ce6f539c06f00c673c4bd`. The original rc-data backing is writable again.

Repaired named app `ap-ZnRwIeyw3C88miARMXEVOo` (`rc-modular-label-future`), input code `7203d91`, durable root `fc-01M8JFRJR7BJF1GTHKNQZGXYTZ`, recovery `recovery-20261129T0147`. The launcher exited after Function.spawn. All 488 existing full-audit receipts are reused only after each immutable manifest hash matches on the new mount. The root will render only the remaining nine original jobs, at most three concurrent writers, 1,800-second per-attempt timeout and two retries. Metadata commits are batched at ten results and bounded to three attempts. All output stays on rc-data under the original production run.

Eleven CPU retry/budget/metadata regression tests passed. Final `make check` passed 261 tests with 30 skips against the pinned participant engine. No new labelled-data wave is launched. The authorised isolated backing-volume fallback was prepared in source configuration and became unnecessary once rc-data publication recovered.

The parent's additional Seat v1 relabel reservation is $1 for 72–144 images under Seat ownership and a separate output Volume. Existing locked A ledger now totals $81.1018 of $100, including the $6.9118 nine-shard repair and 32-audit reservation. Receipt `evidence/seat-v1-budget-receipt.json` records ledger SHA256 `a3b6a5aac67a05bb2bda250b8432ab2961d051c989aa1d30fd74e8ef27f4f9a7`.


## FINAL WAVE PASS — 02:00 UTC
Task MOD-LABEL-CONTINUE is DONE. Input code was `874d29a28f18d12a8e5657841eb846cde3379c54`. Final CPU orchestration source is `7203d91` on `data/mod-label-wave`. Owned paths were A context/evidence, `rc-modal/rc_modal.py`, CPU retry/budget helpers and focused tests.

All 497 planned shards passed certification, covering 71 tasks with exactly 175 unique parents each. There are 12,425 unique parents and 74,550 aligned current/goal camera images. Training has 6,668 parents and 40,008 images. Validation has 5,757 parents and 34,542 images. Office contributes 3,107 validation parents and zero training parents. The other rooms contribute 3,084 workshop, 3,069 real-cell and 3,165 industrial-bay parents. All original job paths match the fixed launch manifest.

Final immutable certificate is `evidence/final-20261129T0159/production_approval.json`, also published at `rc-data:/frames/labels-corrected-wave-20261129a/certifications/final-20261129T0159/production_approval.json`. SHA256 is `b05166f91e8d8b0ae7d26983f2b179a7db95bf64515d84c22b68094f4892ab41`. Exact parent split map SHA256 is `e2f28e708b157945e625d2e045f70ee71bf0cf27ce2a7e8a8172f47ed37c8366`. Coverage report SHA256 is `01cabbe91200011a42aecba860acc65e5f5079e609bc660fd5741a9387b5f646`. All six published files were downloaded and compared byte-for-byte to their local SHA256 values at 02:00:39 UTC.

### Data certification
The source audits verified 374,738 file hashes across all shards. The final independent read-only metadata pass downloaded 535,439,378 bytes and matched all 497 manifest hashes plus records/task hashes. It verified unique parents, exact source paths, parent splits and per-task counts. This pass ran locally through the Volume API after the repaired app completed, using no additional Modal compute job. All 497 shards retain label writer `88bca495bb5c63815d0932ea5275ac85b7bea18cefd7f6395cc52392c2f19b6a` and participant revision `60b22acaa2deda6b93b18d8af04e178f62a7c561`.

Original first10k certificate SHA256 remains `cac77545e8f3e954c68613a8cecf5ec26afe076c3b3bf85adc442d7e8b41f6e0`. Its bytes were checked again after final success. B's frozen 456-shard receipt remains available as its own immutable cutoff. All final data uses the original rc-data backing and original production run.

### Observed coverage
All 14 segmentation classes have visible examples in both train and validation. Every one of the 14 fixture landmarks has visible training examples. The 71 tasks span all 11 planned goal families. Observed fixture X spans 0.534003–0.653998 m, Y spans −0.050998–0.068999 m, and yaw spans −2.007126–−1.134469 rad. These ranges verify the widened layouts in actual records.

Nuts M12/M16/M20 and washers M12/M16/M20 appear as distractors in training. Hex M24 placement goals and the washer-on-M24-bolt relation remain held out. The 14-point fixture labels include hex M24. This bank contains current and settled goal states. Intermediate manipulation and recovery-state coverage remains a separate data task. Annotated difficulty proxies include 489 task-instance frames below 16 visible pixels, 4,671 invisible task-instance frames, 16,360 frames with off-frame landmarks and 64,755 frames with occluded landmarks. These are annotation counts for evaluation planning.

### Durable recovery verification
App `ap-ZnRwIeyw3C88miARMXEVOo`, root call `fc-01M8JFRJR7BJF1GTHKNQZGXYTZ`, returned SUCCESS. It reused 488 certified audit receipts, independently audited one late committed shard and rendered only eight remaining original shards. Its final log reached complete at 01:53:27 UTC. A subsequent check at 02:00:13 UTC confirmed SUCCESS, unchanged final source bytes, zero running inputs and zero backlog, 357 seconds after the first verified terminal success. Raw call graph, child receipts and the success-plus-five-minute receipt are in this final evidence folder.

The old root failed on Volume metadata publication with DataLossError. A later upload exposed the layer-limit condition. Independent inventory and retained child receipts preserved valid outputs. Batching metadata, limiting writers to three and bounded retries allowed the existing wave to finish. An obsolete coverage launcher briefly created a one-CPU sandbox after a local syntax error. It was terminated immediately. Its replacement used the running coordinator, and the final metadata analysis completed locally after that container exited. The build/storage reservation covers this brief attempt.

### Source checks and budget
Eleven focused CPU retry/budget/publication tests passed, twelve existing label/eligibility/restyle tests passed, and repository `make check` passed 261 tests with 30 skips using the pinned participant engine. The initial default-engine check failed on the older Downloads engine's missing SafetyBox, then passed using explicit `RC_ENGINE_DIR` and `PYTHONPATH`. The contract self-test reported ALL PASS for the hold fixture. Model training and closed-loop scores remain with B and evaluation.

The inclusive conservative A reservation is $81.1018 of $100, including the parent's separate $1 Seat v1 relabel reservation. Actual shared billed spend remains unisolated. Eight final render captures totalled 372.30 recorded seconds. The parent continues global allocation accounting under $1,200. Work stayed within the existing production wave and CPU recovery and verification scope. The final handoff is the immutable certificate and exact parent map for downstream data selection.
