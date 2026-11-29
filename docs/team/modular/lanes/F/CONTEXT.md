# F demo collection and DAgger handoff

Task ID MOD-F-DEMO-DAGGER. Human owner Vikkash. Core Codex worker on branch `data/mod-demo-dagger` in `mod-demo-dagger`. Input integration commit `e1648d03cbc4a7f2064ee17f354805fed6b4633a`. Status ACTIVE.

F owns its collection, compact-storage and export helpers in `data_pipeline/modular_coverage/`, the video option in `training/modular_imitation/convert.py`, and this lane. Acceptance requires successful physical completion, exact command/state replay, aligned current/goal RGB, records validation, LeRobot v3 reload and source/split hashes.

## Current production

The deployed source run started at 01:38:45 GMT on 29 November. App `ap-NP7ifTjyEjw7prQ2zP2oCM` is `rc-modular-f-demos`. Durable root `fc-01M8JF8R2ZP7ADTZKRB3JP6G8P` runs `f-demo-production-20261129-0139` from source milestone `01fda19`. It remains healthy and has not been restarted for exporter tuning.

Dedicated Modal Volume `rc-modular-demos-20261129-f1` contains `/demos/f-demo-production-20261129-0139/plan.json`, `calls.json`, `progress.json` and immutable episode TAR/metadata/receipt leaves. Source parents are generated once per task/profile bank and checked for unique IDs and seeds. All 51 training combinations receive breadth attempts, then previously productive routes receive additional parents. Public and widened profiles are used. The 20 held combinations and every reserved evaluation seed remain excluded.

At 01:58:02 the controller reported 276 accepted from 700 completed attempts, 304 unsupported and zero failed jobs. Conservative completed source cost was $4.21. Logical pending calls were 196, including calls queued behind the provider cap. This is a train-only source cohort. It does not establish learned-policy performance.

## Capacity and spend

F's total allocation is $125, including retries and exports. A two-core, 4 GiB source recorder costs approximately $0.1266 per worker-hour at the supplied rates. The controller accounts for completed work, a conservative overhead allowance and worst-case outstanding retries. Source admission reserves within $110, leaving $15 for export and previous pilots.

Parent reduced effective recorder capacity to approximately 100. At 01:50:02, `update_autoscaler` returned `max_containers=100`, `min_containers=0`, `buffer_containers=0`, `scaledown_window=2`. Existing productive children drained gracefully. The parent independently reapplied the same settings at 01:50:27. No workers were killed.

Provider readback at 01:56:21 showed 100 runners, 101 running inputs in the transient sample and 99 queued inputs. Existing converter workers were seven active with no backlog. Static future source and manager admission are 100 in Git. They have not been redeployed over live work, because deployment resets the provider override. The running manager can keep queued handles behind the effective cap.

The initial 200-worker arrival burst is unsuitable for forecasting capped steady-state throughput. Source counts and conversion counts are reported separately. No full 32-episode conversion had published at the last inspection. The official-runtime two-episode smoke took 177.24 seconds, so the conversion ETA remains conditional until a complete block finishes.

## Frozen 500, 1,000 and 3,000 snapshots

Parent lowered the first ACT input threshold to 500 accepted examples. Separately authorised publisher app `ap-B19q5b7b13zPgBv7KVRMxm`, named `rc-modular-f-starter-publisher`, started at 01:54:26.071 GMT. Its root is `fc-01M8JG5F2BFATDYHZMTG3J8GAA`.

The 500 publisher freezes the first 500 committed accepted controller rows in `accepted-500.json`. It checks unique parents and seeds. The existing collector owns all fifteen full 32-episode conversion blocks. The publisher waits for their exact saved handles and owns only the necessary 20-episode tail plus aggregate. Its pinned exporter hashes reproduce the existing smoke's content ID exactly. No simulation parent is duplicated.

Expected roots on the dedicated Volume are `/snapshots/f-demo-production-20261129-0139/accepted-500/dataset`, `accepted-1000/dataset` and `accepted-3000/dataset`. Each final root has `READY.json`, `conversion.json` and `train/provenance/episodes.json`. These thresholds are pending. An expected path is not an admission receipt.

`READY.json` has `status`, canonical `input_sha256`, `files_sha256` for every output file, and `created_unix`. The conversion contains partition counts, repository ID, provenance-manifest hash, reload status and split certification. Full 32-episode v3 shards are content-addressed under `/v3-shards/`. The 1,000 and 3,000 snapshots reuse full blocks, with separate eight- and 24-episode tails. The 500 tail contains 20 episodes.

Exports use fresh staging directories. They reload numeric actions/state, timestamps, instruction and six camera shapes, hash all final files, then atomically rename and commit. Existing certified output can be reused only after its input and file hashes match. Recovery retains saved FunctionCall handles and committed leaf receipts.

## Verified source and export contracts

Source labels are actual post-action absolute commanded joint targets in radians plus absolute gripper opening. Observation images and measured state precede that action. Metadata retains initial target, every requested increment, every applied increment and target history. Recording is 20 Hz with wrist, left and right current/goal views at native 640 by 360 resolution.

Successful replay PNGs are ephemeral. Lossless `libx264rgb` CRF0 streams, three goal PNGs and source metadata form each immutable TAR. Compaction decodes every current frame and checks its pixel SHA against the exact replay image before removing PNGs. Every attempted parent retains outcome, rejection, unsupported flag, steps, protective stop and requested/applied clamp counts.

The first full cloud episode, app `ap-I10kS6Lpnx9eGkrORcNqaY`, solved `ours_tray_b16`, seed 2000200, in 258 steps with zero clamps or stops. Physics took 1.485 seconds. Full recording took 165.002 seconds. Its raw pilot TAR has SHA `ff8004b6e0d64e436974010be81110b7a0de39ae9285062caf441e30fad76903`. It remains separate from production.

Compact pilot app `ap-J2RZegrVA5wgbsNS4RxlLE` admitted all four attempted parents with zero clamps or stops. Workers took 263.72, 330.66, 360.84 and 388.13 seconds. Mean worker time was 335.84 seconds and controller wall time 396.19 seconds. Estimated source cost was $0.0473 plus controller overhead. All four compact readbacks passed.

Local 358-frame lossless source verification produced 82,039,615 bytes in 19.20 seconds. Rematerialisation took 17.02 seconds, with all 1,074 decoded current RGB frames pixel-identical. A local archive-to-v3 export took 26.71 seconds and produced 11,425,429 bytes. Official aggregation and reload passed. H264 CRF18, GOP20 sampled camera PSNR was 35.63–38.67 dB. Twelve recorder/records tests passed.

The production two-archive exporter `fc-01M8JFH12YBNHNNF1K4A0HDGCW` completed in 177.24 seconds and produced 20.5 MB with reload verification. Aggregate handle `fc-01M8JFQVDNNP47M65FF9QKZG5T` passed, after which source admission expanded. Local streaming encoding with one codec thread reduced a 358-frame export from 14.73 to 8.43 seconds. This is prepared source for future exporters. Healthy production work was retained.

## Real-source provenance

`evidence/real59-proxy-intake.json` freezes all 59 human JSON sources from `w3joe/reality-check-dataset` at `39a058fa0a71ab0ae60dbdc14a83bab9e4964551`. All are curated as task successes. Six carry upstream `j6_plus_2pi_corrected=true`, and 53 carry false. Those six flags are preserved. The sampled flagged JSON already contains the corrected J6 convention. No additional wrap correction was applied.

C's complete numeric audit found zero within-episode J6 jumps over pi across 90 episodes and 22,410 rows. Arm actions equal next measured joint states across 22,320 pairs. Those are achieved-state labels. Original commanded targets are unavailable.

One cached 224-frame human source was exported and reloaded locally in 9.88 seconds as a separate real proxy. Goal views are explicitly its final raw JSON observation, with source frame, timestamp and RGB hashes. Task text is explicitly annotation-derived. Older palm-frame and commanded-target equivalence remain unmatched. Real proxy conversion declares its achieved-state semantics and is ineligible for simulation snapshots.

The cloud real proxy root `fc-01M8JFPGG7M67M3573SEW0HNMJ` terminated with zero published assets. All 59 leaf calls failed while downloading source files. The exact error was `huggingface_hub.errors.LocalEntryNotFoundError`, followed by `subprocess.CalledProcessError` from `/tmp/stage_source.py`. This fanout is closed under the parent's capacity instruction. No replacement fanout is authorised by the current capacity rules.

## Held-out evidence and DAgger

`evidence/held20-eval-only.jsonl` preserves the existing pinned truth benchmark's 160 rows across the 20 held combinations. It records five successes, 88 unsupported cases, zero clamped episodes and 31,278 applied steps. These are imported teacher benchmark rows. They contain no camera demonstrations and make no learned-policy claim. They remain outside training exports.

Parent's newer fixed 20-case oracle panel was 0/20, with 15 transport failures, two place failures and three timeouts. Additional mass coverage collection, including actual built-in public tasks, is held until the parent clears expansion after greater than 50% closed-loop oracle success. The existing productive train-only call remains authorised.

`DAGGER.md` defines learner-owned visited states, exact expert labels through deterministic fork/replay, corrective continuation and redemonstration outcomes, rejection and immutable validation partitions. No DAgger states have been collected. A learner checkpoint and a qualified corrected expert are outstanding dependencies.

## Earlier failures and recovery

Initial app `ap-y3LwHAudjH21A5IgPlbDoW` failed local parent selection because the Modal CLI environment lacked NumPy. Parent selection moved into the simulator image. App `ap-mV7fnqGRS3SASYPnxHZIGP` failed remote module-path handling and was closed after confirming zero tasks. App `ap-7l9koBKdPOG1Fh9yErePpo` hit its 120-second RGB replay timeout. The subsequent full pilot measured the rendering time. App `ap-0NiZH0Mk4hHuNaBN5GwIoF` failed an image-build ordering check before work. Dependencies now precede local mounts. Failed and completed source attempts were retained without healthy duplicate collection.

## Next action

Keep the existing source call and converter handles under observation. Publish exact 500 membership, READY, conversion/provenance hashes and timestamp to G2 as soon as certified. Follow with immutable 1,000 and 3,000 milestones. Report the first completed 32-episode conversion timing, capped source throughput, remaining ETA and actual spend. Preserve the capacity gate and the closed real-proxy error until the parent changes them.

## 500 membership and publisher recovery

The exact 500-source membership froze at 02:11:40.508 GMT with 500 unique parents and 500 unique seeds. Its SHA256 is `87769a3f3c2e89780d15332f88b6326974ca6238cf10517a310f0a6ecce2b6d7`. This is the source membership receipt. Dataset READY remains pending conversion.

The first publisher failed at 02:11:44 with `AttributeError` while reading `.object_id` from an unhydrated `FunctionCall.from_id` handle. It had already saved the correct 20-episode tail call `fc-01M8JH54M1T43THF2VRY5HT9G1`, content `93efe87b85d2b8cb54f7d0977a4128d2de2b1f525655b856e5628adf56831c11`. The failure was bookkeeping and preserved every source and converter.

The corrected publisher retains known IDs as strings. Recovery root `fc-01M8JHD1QFVQCRMPQGNXCNJDBP` started at 02:16:03.131 GMT in the same publisher app. It independently matched the saved tail's 20 parent IDs to the frozen membership and reused that healthy call. Readback of `accepted-500/export_calls.json` confirmed 16 unique original converter IDs, including that same tail. No tail or full block was duplicated. The source root and provider cap stayed unchanged.

E's complete train-only source handoff is preserved in `evidence/corrected-expert-intake.json`. It pins Core `40a145350771da3d3dfbfc56b4566348c97f80a4`, carried release kinematics and adapter fingerprint `636383a2ee46cf9555d61090b7a034a6328c3f4ae2f36b91f503cf750946588f`. A future route still needs F's integrated recorder/camera roundtrip and parent capacity clearance. The existing producer remains pinned. Fresh confirmation seeds 901107 and 903113 and public scoring seeds 900000–900003 have zero intersection with the deployed 10,000-parent plan, independently checked by the parent.

## Successor ownership, 02:21 GMT

The previous F worker released its writing lease at the 02:20 GMT handoff. The fresh-context F worker now owns updates to this lane and its assigned collector and export paths on `data/mod-demo-dagger`, starting at `2dc779a6270fd3f56dc793c23d3554c2db528b26`. Vikkash retains release ownership. The 02:20 handoff preserved the original production recorder root, the recovered 500 publisher, all sixteen converter IDs and G2’s admit-on-READY watcher. No work was restarted during the owner transition.

### Same-call and capacity checks

At 02:21:59.959 GMT, 5m56.829s after recovery spawn, direct wait-zero readback returned nonterminal for the same repaired publisher `fc-01M8JHD1QFVQCRMPQGNXCNJDBP`, original collector `fc-01M8JF8R2ZP7ADTZKRB3JP6G8P`, and all sixteen saved converters, including the original 20-episode tail `fc-01M8JH54M1T43THF2VRY5HT9G1`. The committed `accepted-500` directory contained only `export_calls.json`; it had no aggregate dispatch or dataset READY. Only the two-episode smoke shard was committed under `/v3-shards`.

At 02:22 GMT the provider showed 100 running recorder inputs, 95 recorder runners and 98 queued inputs. Export had 16 running inputs and seven queued, aggregate had zero, and the recovered publisher had one running input. The original collector reported at 02:21:36 GMT 697 accepted from 1,446 completed, 541 unsupported, zero failed and $9.95 measured completed source cost. From 02:14:15 to 02:21:36 the observed rate was 16.24 accepted/min, which puts raw 1,000 at about 02:40 GMT if sustained.

A read-only converter progress check at 02:22 GMT observed five fully rebuilt episodes and most of a sixth in existing container `ta-01M8JH45AA0J6YWJE8TC3TV1DR` (request `export-15.json`, 32 episodes) versus three and part of a fourth there at 02:18:57. The container had yet to stage any LeRobot metadata. This is a companion full block, distinct from the 20-episode tail of the 500. Full-shard and aggregate ETA remain unverified. The collector and every required converter were retained.

## Frozen 1,000 source membership, 02:38:41 GMT

The existing collector committed `/demos/f-demo-production-20261129-0139/accepted-1000.json` at 02:38:41.036 GMT. Independent download SHA-256 `ee3890c4fff938a67ae65d2f345bc29ce53b32334b0470669dc04c83488c3bed`. It has 1,000 unique parents, 1,000 unique seeds, 21 authored training combinations, 361,363 replayed steps and 89,951,795,200 archive bytes. The existing frozen 500 is its exact ordered prefix. Every row passed strict train-only checks for task, room, seed, acceptance, protective stop and clamp counts, including exclusion of public scoring and fresh authored seeds. This is the source membership receipt. The LeRobot v3 dataset is still converting.

At 02:39:10 GMT the same collector reported 1,007 accepted from 1,980 completed, 702 unsupported, zero failed jobs and $14.08 estimated completed recorder cost. Since 02:21:36 it added 310 in 17m32.7s, or 17.67 accepted/min. Three exact 500 shards, indices 0, 2 and 3, entered LeRobot encoding at 02:32–02:34. The first had ten staged episode provenance files at 02:37, and the other two had five each. These stages reused the original handles. The 500 aggregate and trainer handoff remain pending the committed converters.

## First required 32-episode LeRobot shard certified, 02:47 GMT

Original converter `fc-01M8JFSD1DYQAHHM7T04D17SSB` completed successfully and committed shard `31379d35483334ef2fc97bc88c472fd5b4c3e5708de564c3a0bb7dc9bfcbed49`. Its READY was independently downloaded at 02:48. The certificate was created at 02:47:24.240 GMT and names 45 files. READY SHA-256 `9a2a420e0fbfd6399a0c6786d1b79ee071c1944ec78e5933bca5f95ce9739ec8`; conversion SHA-256 `a95eee39a63dacc2a71df60f67c853d2705dc7adad192d86604878354aa7347d`. The terminal provider result has 32 successful accepted episodes, 11,068 frames, 390,775,888 output bytes, 3,537.19 export seconds and a valid LeRobot v3 reload. The complete receipt is `evidence/starter500-first32-ready.json`.

At 02:47:41 GMT the existing collector reported 1,160 accepted from 2,240 completed, 783 unsupported, zero failed jobs and $16.12 measured completed recorder cost. No new jobs were started for these checks. The 500 aggregate still needs the remaining 14 original full shards and the existing 20-episode tail. The first-shard elapsed time alone does not establish the tail allocation time or whole-dataset READY ETA.

## Exact 500 tail allocation and one-block timeout recovery, 02:54 GMT

The original tail `fc-01M8JH54M1T43THF2VRY5HT9G1` began running at 02:47:20.362 GMT after its queue wait. A read-only request check confirmed 20 frozen episodes, 7,360 frames and content key `93efe87b85d2b8cb54f7d0977a4128d2de2b1f525655b856e5628adf56831c11` in existing container `ta-01M8JG2CEMXPDSTS1PWBV2RM9R`. Frame-scaled conversion rates for three successful 32-demo shards project a tail finish around 03:24–03:28 if sustained.

At 02:52:03 GMT original required converter `fc-01M8JG10TGYDZKQBVA3SPFJGFY` hit Modal `FunctionTimeoutError` after 3,600 seconds, while encoding. Its last observed staging contained 20 provenance files and had no complete dataset certificate. Publisher root `fc-01M8JHD1QFVQCRMPQGNXCNJDBP` propagated the same terminal failure. Call-filtered last 20 lines and exact result are saved as `evidence/starter500-block1-timeout-tail20.log` and `evidence/starter500-block1-timeout-recovery.json`.

The repaired publisher `fc-01M8JKK231G5MSK4SBJPH1ZKME` started at 02:54:17.258 GMT in the same app. It attached to all persisted original IDs. It spawned `fc-01M8JKK5MXW5MHJGB6H0R739SM` at 02:54:20.872 for only the timed-out block, with unchanged content key, exact saved source and deployed converter, 5,400 seconds and two automatic retries. The dedicated Volume committed its per-content recovery receipt. Publisher recovery can reuse a valid completed block or saved replacement and never replaces an active original. Base exporter cap 15 and recovery exporter cap one preserve the 16-container combined ceiling. The recorder remains capped at 100.

At least three original 32-demo shards are certified. Measured source size and throughput put the original failure's replacement near 04:00 GMT if sustained, plus the final aggregate and any other exact terminal recovery. This supersedes the tail-only conditional ETA for 500 READY. The ACT watcher still awaits that exact certificate.

### Same recovery calls verified and all original full shards accounted for, 03:09 GMT

The exact recovered publisher remained nonterminal at 02:59:42.934 GMT, 325.68 seconds after launch. Its same first replacement remained nonterminal at 02:59:43.058, 322.19 seconds after launch, with one running input in the recovery pool. The original full blocks 0, 2, 3, 4, 8, 10 and 14 are certified, for 224 episodes. Blocks 1, 5, 6, 7, 9, 11, 12 and 13 each hit the original 3,600-second timeout. The active publisher saved eight exact replacements with unchanged memberships and content keys. Their app call IDs and timeout lines are in `evidence/starter500-timeout-recovery-set.json` and `evidence/starter500-timeouts-tail20.log`. The original 20-episode tail remained active.

At 03:08:24 GMT the provider showed 12 base and four recovery converter inputs, 16 combined. The base target is eight while healthy originals drain. Four recovery inputs await newly freed slots. We preserved every healthy and completed call. Recorder inputs remained at 100. The 500 READY still depends on the original tail, every saved replacement and the aggregate. The prior 04:00 projection applies to the earliest individual retries; whole certification depends on the last queued recovery's allocation.

At 03:08:50 GMT the same collector had 1,534 accepted from 2,883 attempts, 985 unsupported, zero failed recorder jobs and $21.13 estimated completed recorder cost. The 1,007-to-1,534 source window measured 17.76 accepted/min, which projects raw 3,000 near 04:31 GMT if sustained. The existing collector was configured for three hours from about 01:38 GMT and may need later publication handoff even when it freezes raw 3,000 on time.

All 32 original converter receipts for the already-frozen 1,000 membership were independently matched by content hash, including the eight-demo tail. The publisher now supports local 1,000 and 3,000 recovery from exact existing IDs and reuses replacements shared with the 500. A local callable test passed for 32 exact IDs, reuse of a prior timeout replacement, aggregate idempotence and rejection of an unsupported size. These successor changes have not been deployed over the active 500 publisher.

### Original tail certified and eight recoveries admitted, 03:38 GMT

The original tail `fc-01M8JH54M1T43THF2VRY5HT9G1` certified at 03:26:56.703 GMT with 20 accepted, 7,360 frames, 2,344.103 export seconds and a verified LeRobot reload. The READY SHA-256 is `23171bd3da6c4359734042ea44c1e6db477775b6e72e16dc26da01fedab85606`. Together with seven original full blocks this commits 244 of the frozen 500 episodes.

At 03:38:09 GMT the provider showed eight recovery inputs dispatched and zero waiting, seven recovery runners while the eighth provisioned, and nine base inputs with eight base runners. Temporarily moving four recorder slots to the eighth recovery kept the same 328-vCPU and 656-GiB working envelope. Before assigning that slot, the existing `record_one` function had drained to 96 running inputs and 88 runners, with verified `max_containers=96`. No extra total resource capacity was requested and zero healthy calls were cancelled. Restore the original recorder cap of 100 after at most eight base converter inputs are active.

The last admitted replacement is the unchanged 11,795-frame block 13, `fc-01M8JMAD2GJJEV9KXCW8NVB1ME`. Frame-scaled observed export durations put its finish near 04:38–04:45 GMT, followed by aggregate and publication checks. Conditional complete 500 READY is about 04:40–04:50 GMT if the current recovery cohort runs through. At 03:37:10 GMT source progress was 2,025 accepted from 3,737 attempts, 1,254 unsupported, zero recorder failures and $27.84 completed source estimate. Recent 17.34/min projects raw 3,000 near 04:33 GMT if sustained. Both conditioned estimates are separate from certified READY.

### First timeout replacement certified, 03:54:36 GMT

The exact block-1 retry `fc-01M8JKK5MXW5MHJGB6H0R739SM` completed with 32 accepted, 11,711 frames and 3,578.150 measured export seconds. Its content key `c556dfe3a57cb6de5125c253c2c8c9246e6d2852ccc0db69089e50f77ef41128` is the original frozen block key. Independently read READY SHA-256 `eb48dcae86c23cb3385defeaa47789b4e059976d3b5f68c8d606ee6c577159c7`, with 45 certified files. F500 now has 276 converted episodes. Seven recoveries remain live, with no further failure. The freed slot returned to the base queue, with caps nine base and seven recovery.

Exact last admitted block 13 was executing in existing `ta-01M8JP2C5SSHE90W4AMKHQGAER`. Its 32-episode request was written 03:37:39.677 GMT and matched the frozen first parent. The exact call was nonterminal at 03:43:27, more than five minutes after execution began. Recorder cap 100 was restored after base returned to eight active inputs. Provider confirmed 100 recorder inputs and eight each in base and recovery at 03:41:05, without Extra CPU allocation.

Repository `make check` passed with 283 tests run and 30 skipped, after using the existing cached OpenCV 4.13 build via `PYTHONPATH=/Users/vikkash/.cache/uv/archive-v0/pVjShfEbCV5s-S9O`. The system Homebrew OpenCV had a missing `libx265.215.dylib`; no host dependencies were changed. The Hold contract smoke ended `ALL PASS`. Three focused recorder contract tests and the local snapshot recovery call test passed separately. These checks do not score manipulation or qualify any policy.
