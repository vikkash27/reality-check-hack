# Active Reality Check plan

## Current decision — trained policies and held-out coverage


### 02:54 GMT — Checkup owns the paired run; H100 training recovery

Checkup chat `01a224f8-6c49-7451-a3e8-4556418c2a26` owns the only resumed paired 84 candidate, using the finished 84-row baseline. All other paired drivers remain held. Controller safety owns the fixes and exact-case acceptance. The unguarded step-290 reproduction matched its original RGB, states, steps and 1,592.2 N stop. Guarded acceptance and a final paired score are pending. Vikkash retains final submission approval.

H100 main segmentation completed all 16 epochs. E16 mask AP50/.95 was .91659/.58106; the best evaluated E10 was .91706/.59543. Native final ONNX b59e2844… matches the skipped-validation E11 graph rather than E10 or terminal E16. Checkup has sole validation of that exact native graph. A10G pose E6 retained .995/.995 in 230.08 s (pose loss .34275, box .19031, visibility .08522), checkpoint ad73f6fa…. The raw E16 and pose E6 graph validations have existing V0 calls. Fast E8 finished; its immutable graph d45ee95b… and preceding E6 are retained.

The released H100 slot was reserved to fine-tune physical-support pose before ACT. GPU call fc-01M8JKAB3SHMJVB4HBSA8RCFT8 selected pose E6 and exited before training because data_pipeline was missing from its isolated image. Its actual GPU name was not measured. The corrected isolated source 56bbbea passed seven tests; exact-image CPU preflight fc-01M8JKHQ34ZWZDYTWZGSDRZYS0 is checking the 4,800-frame release and checkpoint transfer before a new H100-only permit. No change to B’s deployed app. ACT is held for this allocation; converted-500 READY was absent on the live Volume. Source collector was at 1,242 accepted from 2,380 attempts, zero failed jobs, $17.24 completed worker spend. Live November meter $74.90016 gross and $0 billed; conservative gross plus existing caps $1,114.90 of $1,200. No submission.

### 02:45 GMT — motion benchmarks paused by Vikkash

The stale main-e2/pose-e2 candidate stopped with 68 of 84 scored rows (24 public, 44 held-out). All 84 baseline rows are preserved in /private/tmp/rc-v0-fixed-paired-0232. No matching host or Docker benchmark worker remained at verification. One simulated protective stop reached 1,592.24 N at step 290. There is no final paired estimate. The earlier completed 8+20 diagnostic scored 7/8 public, 0/20 held-out, zero protective stops on its separate seeds. Keep those results separate. Baseline Git 7536371, HF 3aa6a60; best official 17.03. The actual V0 bank is 57a51711…, distinct from the unused E alternative.

No replacement panel or submission while paused. Resume a replacement only after the observable motion guards clear the exact safety case and Vikkash resumes the benchmark. Submission always requires his explicit go on the actual Git and HF pair. The protected original perception trainers and stationary evidence are preserved. The 960 crop pre-stage has its original CPU-only handle. No new GPU lease was issued by integration. Resource priority on resumption: the first free eligible GPU goes to the certified expanded pose fine-tune before ACT when competing; both original physical slots were occupied at last verification. Latest live meter $68.97014 gross and $0 billed.

### 02:34 GMT — trained pair available, release held

| Work | Verified state |
|---|---|
| Release decision | Vikkash retains final go. The sole coordinator will report READY TO SUBMIT with the actual Git/HF pair only after the exact deployable candidate passes all gates and the fixed paired comparison. No automatic submission. Use 8 public and 20 frozen cases for each integrated model, including public failures. Preserve the separate rotating 60+ case training banks. |
| Optical candidate | Builder dabd284, seven of eight public (4/4 tray and 3/4 fixture), zero of twenty frozen, zero protective stops and zero episodes over 120 N across 28. Mean precision .855978 and 519.86 steps over seven successes. Organiser ARM64 stock selftest 10/10; no judged AMD64 claim. Historical best official 17.03, pinned fallback 7536371/3aa6a60. |
| Score and comparison | The organiser weights each four-repetition public task by 1 and each hidden task by 1.5, denominator 8. Harness proxy uses 25% public mean and 75% equally weighted authored held-out task mean, including organiser partial scores. For dabd284, 78.264537 public and .915093 held-out yield an estimated 20.25. It fails the four-completion minimum. Require estimated score strictly above 17.03, public >=6/8, frozen >=4/20 and zero stops together. Before release compare exact candidate vs fallback over three seeds per case (84/arm for 20 held-out), report score, uncertainty, success, Q, time, stops and peak force and obtain human go. |
| H100 segment | Existing main call fc-01M8JGSS3XWX18N7DHQ0JP810G. Actual mask AP50 / AP50–95: epoch 2 .75947/.50083, epoch 4 .85278/.50494, epoch 6 .91562/.56842. E6 took 86.88 s, box/mask/cls/DFL losses .30677/.28585/.26302/.77910. Every odd epoch retains the last actual validation. |
| A10G pose and fast segment | Shared existing call fc-01M8JH0KEG1TMGK4TNP91E2MSQ. Main pose e2 325.31 s, keypoint AP50/.95 .995/.98763; e1 pose and visibility losses 2.50441/.46525. Fast actual mask AP50/.95 e2 .58765/.36266, e4 .78865/.47126 (175.10 s). Native e5 best alias inherited e4 fitness; e4 f596c0d6 remains its measured checkpoint. Checkup owns fast per-class and CPU/GPU p95. B owns main per-class and publishes immutable validated checkpoints. No redeploy or restart. |
| Trained capsule | Main e2 pair, controller dabd284, independently validated on the same 2,520 frames from 420 parents. CPU mask AP50 .75117, keypoint AP50 .995. First production capsule /private/tmp/rc-lead-trained-intake/production-dabd284-main-e2, receipt 516432d5b5b3a28862018c2f492795de3654255991860249e2f5a5c2c4bd1386. Intake owns stock selftest; E owns the scored 8+20. First experimental six-view sample produced six valid actions. No trained closed-loop result yet. |
| Demonstrations and learners | Source at 02:30:42: 857 accepted / 1,720 attempts, 623 unsupported, zero failed jobs. Source worker spend $12.0954. Rolling blocks of 32 convert on arrival. At 02:32 all 16 distinct converter handles and repaired 500 publisher fc-01M8JHD1QFVQCRMPQGNXCNJDBP remained nonterminal. Raw 500 membership is frozen. ACT watcher PID 97544 is live, holds exclusive admission for one H100 when converted 500 is certified/readable. No production ACT call yet. |
| Budget and operations | November meter at 02:30 was $63.65013 gross, $0 billed. Conservative gross plus $1,040 in existing caps = $1,103.65 vs $1,200. Starter, CPU recorder cap 100, no purchases. A conditional $10/1h pose-v1 reservation sits within V0 and cannot displace ACT or require training-app redeploy. Desktop cleanup removed integration/Skills checkouts; recovered from retained Git snapshots and restored original paths. Missing-case-only E recovery used byte-identical pack. H gate tooling merged at 6133acb (12 tests); B training/export at 20c1fb0 (15 tests). |

### 02:22 GMT release ownership

Release and budget belong to chat `01a2251b-7ca9-73c3-ad5d-f86c77297864` on the existing integration checkout at `3fa5e0c`. Its fresh Sol worker `/root/perception_b` owns the existing H100 and paired A10G calls. Training launch source is `2d2930d`, CPU export source `d4c7efe`, and prior B has relinquished at `f46476d`. First fast segmentation checkpoint exists on rc-perception-models under `training/ssd-active2520-fast-yolo11n-seg-8ep/weights/epoch0.pt`; B owns the pinned export and C owns the sensor-only experiment. Epoch 1 completed in 158 s with box/mask/cls/DFL losses 0.5855/0.8311/1.254/0.8184. First validation is due at epoch 2.

A's new coordinator is `01a2251b-53b0-7780-b7de-73a89081a6be`. C/E/Skills is `01a2251b-448f-7e60-af93-d87ebadac781`. F and ACT have passed to `f_fresh` and `act_fresh`. At 02:21 F reported 679 accepted, 1,415 attempts, 100 recorders. The 500-member converted READY remains pending. D relinquished to C at `e20d4d4`. Active wrist inspection remains experimental: 36/140 valid seats and 0/292 invalid confirmed, with 36/296 XY estimates beyond the fitted bound. H is checking local release-verifier compatibility with the 20-case gate.

At 02:23 the workspace meter was $59.00013 gross and $0 billed. The conservative existing allocations plus meter total $1,099.00 against $1,200. Latest public `c5ad9ea` was 4/8 with zero protective stops. Replay matched all eight initial/final states and scores, peak flange speed 0.39758 m/s. Its held-out stage remains sealed. No submission.

### 02:14 GMT status

| Work | Evidence |
|---|---|
| Production GPU work | Main segmentation on NVIDIA H100 80 GB, `fc-01M8JGSS3XWX18N7DHQ0JP810G`. At 02:13:53 its local SSD staging had copied 15,000/38,580 selected images, averaging 14.30 MB/s. Pose and fast segmentation share one NVIDIA A10G, `fc-01M8JH0KEG1TMGK4TNP91E2MSQ`, 31,500/38,580 staged at 45.48 MB/s. Both device names come from CUDA. No production loss or epoch/checkpoint at this snapshot. Seg staging continues undisturbed. |
| Fresh sensor-only results | On 28 cases with identical reset RGB and physics, initial optical source `a534aeb` was **public 1/8, held-out 0/20, 0/28 protective stops**. Archived `7536371` was **public 6/8, held-out 0/20, 0/28 protective stops**. Three-camera `ddcae0d` improved assignment on a rotating 60-case training reset set to 38 correct, one wrong, 21 abstentions. Its sensor-only physics gate is pending. No slot used. |
| Rotating oracle experiment | 27/60 successes. Remaining first failures place 16, transport 12, grasp 4, verify 1. Mean precision 74.87% and 359.33 steps over successes. Across all 60, mean steps 764.45, three protective stops and 30 step limits. Earlier 9/20 and 15/20 tuned sources both fell to 4/20 in independent fresh oracle tests and failed the public gate. |
| Demos / learned | The first 500 raw accepted source rows were frozen at 02:11:40, exact membership SHA-256 `87769a3f3c2e89780d15332f88b6326974ca6238cf10517a310f0a6ecce2b6d7`. They span 21 training combinations without reused scoring seeds, stops or clamps. Demo recorders capped at 100. The 500-episode LeRobot aggregate was pending; ACT has no production GPU call yet and will use a single H100. SmolVLA production follows ACT. |
| Billing | November workspace meter $54.5701 gross, $54.36 compute credits applied, $0 billed. Conservative $1,040 gross allocations plus the current meter total $1,094.57 against $1,200, intentionally double-counting already used allocation for this upper bound. Starter and billing settings unchanged. |

Latest red calls: L4 `train_pose_and_fast_l4` `fc-01M8JGSSB0TPVGTX6DGFV6Y5QG` ended by intentional cancellation, as confirmed by the Modal client. Separate `expand_compact` `fc-01M8JH5R355RGR4CDMXMF41D9Q` failed with `KeyError: 'source_manifest_sha256'`. The 500-demo publisher `fc-01M8JG5F2BFATDYHZMTG3J8GAA` failed when reading `object_id` from an unhydrated restored child handle. Source membership was already preserved. Each owner is reconciling superseding receipts before retrying missing work. [Label tail](/private/tmp/rc-lead-expand_compact-tail20.log) · [L4 tail](/private/tmp/rc-0213-train_pose_and_fast_l4-tail20.log) · [Publisher tail](/private/tmp/rc-lead-starter-publish-tail20.log).

### Current release and tuning rules, 02:08 GMT

Use rotating panels of at least 60 authored cases with fresh seeds for every tuning iteration. A separate frozen 20-case gate stays out of tuning, demos and DAgger. Preserve the original 7536371 grasp, carry and place primitives for the public part and seat operations, selected by observations and semantic operation rather than task name. A public result below 6/8 or any protective stop rejects the change. Keep the prior passing version available.

Use joint-feasible grasps and carry poses, testing J1/J3 limits, the safety box and the 0.45 m/s flange-speed bound before movement. Nut/washer verification requires tilt <10° and seat-height error within 1 mm. Uncertain visual measurements cannot confirm seating. On failure re-grasp and re-place at most twice. Report residuals, failed phases, steps and protective stops.

Submit the first exact runtime-observation build scoring **public ≥6/8, zero protective stops, and fresh held-out ≥4/20**. Use the next team slot. Report the weighted score estimate separately from the official leaderboard. This gate supersedes earlier numerical thresholds and allows the explicit optical provider for the first submission. Retain 11:30 GMT freeze, 12:00 final submission, 12:30 cutoff.

The frozen 9/20 development version yielded 4/20 fresh and 2/8 public (two public protective stops). The frozen 15/20 version yielded 4/20 fresh and 3/8 public (one protective stop). Neither qualified. On 14/16 and 15/16 held-out misses respectively, the vertical transport selector rejected all candidates. Package `a534aeb` supplies the runtime RGB optical provider, now available for a closed-loop trial. No trained or optical submission has been promoted.

### Historical release decision, 02:01 GMT

An explicit optical policy using only permitted observations can now qualify if v0 is late. Preserve each model's validation thresholds when choosing trained weights. Freeze the 9/20 oracle controller, confirm at least 9/20 on 20 fresh case seeds and at least 6/8 public, then test the exact sensor-only entrant and use the next slot if it beats 17.03 and has a held-out success. Both fresh oracle and actual sensor-only numbers must identify their observation sources. The earlier 11/20 threshold still governs broad demo expansion. Feature freeze 11:30 and final submission by 12:00 GMT.

Fixed oracle panel on the first alternate transport strategy reached 9/20 after 5/20 on the preceding revision and 0/20 initially. The 9 successful cases averaged 77.465% precision and 724 steps. The 11 failures were place 4, verify 3, grasp 2 and transport 2. Deeper trace review classified three baseline timeouts as false verification: M24 nuts were left on edge. Add wrist/pose tilt and position checks with at most two regrasp/replacement retries. An alternative triggering three protective stops was rejected. An independent worker is preparing an explicit optical perception mode, while C and E evaluate fresh cases without waiting for the GPU runs.

The slow perception scans used the source Volume. Superseded independent fast call `fc-01M8JG07V8S4R2GFGVQRGC2XES` was cancelled intentionally for main priority, while `fc-01M8JG07ZC0QPNWBNXSPB2PBPA` was pose. B is replacing these input paths with local SSD staging, reusable per-head Ultralytics cache and per-file audit logs. At 01:59:47 before replacement the original verifier counted zero corrupt through 8,457 pose / 11,232 seg records; representative pinned verifier sample passed 20/20 image/head pairs. Final complete local scan determines exclusions; no blanket coordinate changes.

### 01:54 GMT live checkpoint

| Work | Measured result |
|---|---|
| GPU allocation | `rc-modular-perception-training-b`, app `ap-OhV8s4QmiVyPWblAHfGyPv`. Main seg `fc-01M8JG083R2SD599CEB02BA9R5` and main pose `fc-01M8JG07ZC0QPNWBNXSPB2PBPA` each running on a distinct H100 80 GB. Both preparing data, no production loss/checkpoint/epoch time yet. Fast segmentation has no GPU. B is implementing shared pose/fast execution and will try L4 or A10G for calls unallocated over five minutes. |
| Execution | Generic controller `60da1e4`, exact poses expressed in robot-base coordinates, one case on each of 20 authored held-out packs, seed 900000. Success 0/20. First failures were transport 15 (all carry waypoint timeouts), placement 2, timeout 3, grasp 0, verification 0. Mean steps 1,200. Precision on successes is undefined. C and Skills own the carry/watchdog correction. |
| Demo intake | 69 accepted at 01:52:15. Fourteen in the previous 67 seconds, or 12.54/min. At this rate 500 around 02:27, 1,000 around 03:06, before conversion. The 100-worker cap was applied and previously admitted workers are draining. At 01:54 the demo app had 142 total containers (including orchestration), down from 202. |
| Learners and spend | No production ACT or SmolVLA GPU allocated. Single-H100 SmolVLA smoke saved checkpoint 000005. Export guard `9bc22b0`. At 01:50, $42.86 gross metered and $0 billed after credits and egress allowance. |
| Labels | Original wave finished 497/497 shards with 12,425 scenes and 74,550 images. A reports 40,008 train / 34,542 val under original partition and zero shard failures. Existing v0 split remains pinned. New CPU physical-support label call `fc-01M8JFZQEQ63AR99B5PEHER1J3` started its 20-parent pilot. |

### Starter queue and reporting

Use the existing Starter plan and usage credits. Each GPU call requests one H100. Queue main 16-epoch segmentation and pose first, the eight-epoch fast model second, ACT with at least 500 accepted episodes third, and single-H100 SmolVLA fourth. Preserve checkpoints before retiring superseded jobs. SmolVLA export requires the trainer to finish and publish a nonempty, valid report naming the completed checkpoint.

At 01:50 GMT the workspace billing CLI returned $42.8601 gross metered, $42.6500 in compute credits applied, $0.2101 of egress allowance and $0 billed. The CLI does not report unused credits or an account-specific GPU limit. The published Starter defaults are 250 live containers and 10 concurrent GPUs. Retain the $1,200 projected stop. No plan or billing configuration change is authorised.

The 01:49 inventory showed 207 live containers across the workspace. F accounted for 202. Its live recorder was capped at 100 at 01:50. At 01:51 it was draining 198 previously admitted inputs. At 01:49:33 the last committed root count was 54 accepted episodes. SmolVLA completed a five-update single-H100 smoke; production ACT and SmolVLA have no training results. The superseded 40-epoch perception calls stopped before the first checkpoint. Updated production handles, epoch times and five-minute allocation status follow when observed.

Write status every 20 minutes here. Include actual allocated GPUs, epoch/loss and checkpoint, oracle success and first-failure histogram, accepted demos and gross/billed spend. Send chat updates only for requested results, material changes or blockers.

### Execution experiment and next slot

Run the merged generic controller with exact poses and target assignments through the normal practice physics on a fixed 20-case authored held-out panel. Record each case’s first causal failure in grasp, transport, place, verify or timeout and report successes separately. Fix the most frequent phase, then repeat on the same seeds until at least 11/20 succeed. Substitute sensor-derived production models on that same panel and run the public gate. Oracle inputs are confined to local diagnostic evaluation.

The 0/129 held-out result was recorded for the previous submitted `7536371` fallback. The older `c11228af` comparator had 0/142. The 160/160 correct goal assignments were measurements with exact image labels. There is no measured closed-loop score for the new generic controller in those figures. Keep productive demos running. Expand the repaired expert across packs after 11/20 oracle successes, preserving evaluation splits.

Release the first deployable runtime-observation build whose harness estimate exceeds 17.03, public panel reaches 6/8 and at least one held-out case succeeds, at the next open team slot. Feature freeze is 11:30 GMT, final submission 12:00 GMT. Vikkash coordinates the slot. Record split success, precision and steps from the exact non-oracle candidate before submitting.

Run 205 used the exact 7536371 public fallback with HF 3aa6a60. Official score 16.85, compared with 17.03 on run 166. All eight success flags and seven public rows were identical. Tray repetition 3 retained full precision but rose from 205 to 309 steps. The public means were 74.71 and 60.08. All four hidden tasks scored zero. Keep 7536371 as the public fallback. The current submission gate supersedes every earlier time-based submission proposal below: a trained or explicitly optical build with **at least one held-out harness success** and **at least 6/8 public successes** is eligible. Aim for at least 50% on held-out combinations. Show the public and held-out success, precision, step denominators and reasons first. No hidden-task or evaluation-infrastructure probing. The 4am fallback submission is superseded; run 205 already consumed its slot.

The v0 source cutoff has 68,400 certified images from 456 shards. The approval SHA-256 is `9fbdeafd07f2a88e18de41bae24dcdf1ab910a7e922ce6f539c06f00c673c4bd`. The revised active split uses 36,060 training images and 2,520 validation images in complete six-view scenes. Every original validation scene belongs to the held-out office, a held-out task combination or both. The unused 29,820 validation images remain reserved. A has independently certified 73,200 images for a subsequent cutoff.

Latest training direction is one Modal app, H100 singles, 640 pixels, a 15–20 epoch main pair with early stopping, plus an eight-epoch fast model. Validate every two epochs, persist epoch checkpoints and preserve `best.pt`. Declining loss and a saved checkpoint are sufficient training proof. Report stage timings from real loss and epoch telemetry. The mask mAP50 >0.70 and pose mAP50 >0.60 thresholds apply to every candidate before integrating production weights. The original 40-epoch calls accepted at 01:44 were seg `fc-01M8JFJVPCN8MP8FDBC0S89HFR` and pose `fc-01M8JFJVT9FXT708996SM2XN95`. B owns superseding these calls without double-spending. The gross team ceiling is $1,200.

A owns fresh pose-v1 labels for observed posts, washer and nut seats. Until those trained anchors are available, the generic controller and goal-assignment workers are grounding supports from part and fixture masks. The source-only controller through `f293f8c` is merged. It passed 31 focused tests. No paired trained harness score exists yet.

Demo recording starts now on supported public and authored scenes, with separate partitions and successful-only admission. Launch ACT and SmolVLA at 1,000 accepted training episodes, retrain at 3,000, then use DAgger policy visits. Goal matching and the generic controller proceed in parallel. Use one scene-driven loop, live perception, part-specific grasp strategies, wrist-guided final 3 cm, bounded regrasp and a phase watchdog. Unknown tasks must not fall through to a public-only controller. Untrained public precision tuning is paused.

Use 20-minute entries in this file. The user cancelled 30-minute chat summaries. The explicitly requested near-term items are the measured five-pack audit and generic build ETA, and the training app IDs/ETAs within 15 minutes of the latest training request. A pilot validation metric is not a production validation metric. Core/harness, perception, and demonstration/learner work now have separate coordination chats with isolated worker files. The parent owns budget reconciliation and release.

## Score checklist — evidence required

Each box refers to the exact production source and model revision. Later-stage development may run in parallel. Submission allows trained or explicitly optical perception and requires at least 6/8 public successes, positive held-out success and an improvement over the previous paired entrant. Higher stage gates determine promotion strength. An available hourly slot alone never triggers submission. Official fallback is 7536371 with HF 3aa6a60. The best official comparator remains run 166 at 17.03. Scores on authored packs are estimates of generalisation.

### Stage 1 — Unblock hidden combinations

- [x] Audit exact fallback branches, selectors, poses and unknown instructions. [Route audit and traces](../../../evaluation/modular_skills/evidence/route-audit-20261129/README.md), commit 1b964e8. Five team-authored held-out packs across four seeds yielded 20/20 full-horizon holds, no joint deltas and unchanged gripper. Three distinct seed-900000 instructions failed parsing and two failed nut grounding. Explicit M42 was demonstrably dropped for M30 on a separate probe. Official hidden behaviour beyond the four zero scores is unknown.
- [ ] Remove task-name and public-phrase routing from the production entrant. Verify using an exact packaged entrant with unfamiliar inputs; inspection of isolated helpers is insufficient.
- [x] Visually check ten fixture-label overlays on the production snapshot. [Images and measurements](lanes/FIXTURE-QA/CONTEXT.md). All 125 in-frame anchors and 15 out-of-frame flags agreed with fixture geometry. The schema covers six seat mouths and eight block/tray corners. Post grounding needs another observable feature.
- [ ] Train both production models on the full certified cutoff. Record production per-class AP and the epoch-five validation metrics. [GPU and model evidence](lanes/B/CONTEXT.md). The 222-image training split was a smoke run.
- [ ] Infer part→seat with the current/goal observations and semantic cross-check/fallback on actual production predictions. [Matcher evidence](lanes/GOAL/CONTEXT.md) at 033a974 gives complete plans on 160/160 authored held-out cases and 40/40 confirmation cases using exact visible masks/keypoints. Predicted masks/keypoints and degraded-view language fallback remain separate acceptance checks.
- [ ] Package and exercise the single perceive→infer→order→pick→place→verify→repeat loop on all supported part and seat families, including multi-part orders and task-agnostic clutter handling.
- [ ] Submit first trained build with held-out success >0 (aim ≥50%), public ≥6/8, matched improvement, selftest and practice evidence. Include both panels with denominators before using a slot.

### Stage 2 — Make held-out performance reliable

- [ ] Rank the top three *measured* failure reasons using public and authored cases and compare with organiser-disclosed aggregate results. Repeated holds are the leading measured fallback failure in the five-pack audit.
- [ ] Demonstrate pose-specific grasp and regrasp after slip on upright, side and leaning bolts, nuts and washers.
- [ ] Demonstrate wrist-based in-hand offset compensation.
- [ ] Demonstrate phase watchdog and bounded replanning; count full-horizon episodes on held-out tasks.
- [ ] Train v1 with ≥10k images including rare parts, failure cases and lineage-verified teammate restyles. [Restyle admission](../../../data_pipeline/modular_perception/V2_PLAN.md).
- [ ] Promote after ≥70% held-out success and paired improvement over the last submission.

### Stage 3 — Precision and safety

- [ ] Close-loop wrist servo to inner-quarter tolerance before release.
- [ ] Demonstrate compliant final 2–3 cm, 60 N stop/recentre/retry using an available calibrated signal or document the runtime limitation. Demonstrate zero repetitions above 120 N on the measured evaluation panel. Run 205's public advisory exceeded 150 N in 1/8.
- [ ] Verify the placed part after release and correct displacement above 1 mm; quantify measurement error before accepting that threshold.
- [ ] Promote after ≥85% held-out success and ≥90% mean precision; preserve public floor and paired improvement.

### Stage 4 — Speed

- [ ] Profile steps per phase, trim waits and approaches, preserve 0.45 m/s speed guard.
- [ ] Demonstrate <400 steps per repetition, counting failures.
- [ ] Promote only with a paired harness improvement.

### Stage 5 — Learned alternatives

- [ ] 3,000 distinct accepted, replay-verified training episodes, with public/coverage mix and held-out records isolated. Start eligible learner jobs at 1,000 and retrain at 3,000.
- [ ] Train goal-conditioned ACT and SmolVLA and run expert relabelling of learner-visited states. Audit real J6 wraps and distinguish real estimated actions from simulator commands. FLUX 3 Action remains licence-locked.
- [ ] Switch a skill only if the learned version wins the matched held-out comparison. This work does not block earlier stages.

### Release and budget

- [ ] For each submission, archive Git/HF pins, exact selftest and practice logs, paired public/held-out table and verified cooldown. Run 205 is already scored; do not resubmit it.
- [ ] Preserve the 10:30 GMT feature freeze and 11:15 accepted-final target ahead of the 12:30 deadline, unless the user or organiser changes them.
- [x] Record active financing limits. Aggregate gross team allocation $1,040 plus opening workspace metering $21.8629. Latest independently observed workspace metering $26.56, $0 billed after credits; billing updates may lag or be revised. Stop above $1,200 projected; retain per-job timeout reservations in lane ledgers. New jobs require budget headroom before launch.
- [ ] Measure 71×8 fan-out turnaround <15 minutes per merged entrant, cache exact duplicate case outputs, keep immutable candidate/weights/config fingerprints and report slow or missing cases.

## Training and durability checkpoint — 01:34 GMT

| Workstream | Actual app / call | Measured state |
| --- | --- | --- |
| Original label inventory and missing-only recovery | `ap-hCmcQtjNzSPOdrAYctozrK`, `fc-01M8JDQSM33QPH2GWM2R375KFG` | 357/357 existing shards independently verified (53,550 images). At 01:33 a further shard had completed: 358/497, 53,700 images, zero reported failures. |
| Historical one-H100 smoke jobs | Deployed `ap-MREEO7vMfVGV2hqYWJ6bHP`. Replacement manager `fc-01M8JEJ9WG4KABH4BBKVMPZVPT`; segment `fc-01M8JEN4QGDX2XDR2AEDZN3W7T`, pose `fc-01M8JEN5JCSC66NP6PEETDSA16` | Same manager verified after five minutes. One epoch on 222 train / 78 val images: mask mAP50 0.0319, mask mAP50–95 0.0157, fixture-box mAP50 0.0016, fixture-keypoint mAP50 zero. Optimizer-update proof is required before treating a smoke checkpoint as trained. Historical smoke run. The 68,400-image v0 cutoff supersedes both earlier proposals. |
| Full certified snapshot / v1 | Deployed freeze `fc-01M8JEWBTGCR5YJ62FH7ENK24V` and independent controller `fc-01M8JEWC21FQW8JB185EE9G032`. Four-H100 smoke `ap-LHI2hvr1ArcAulSSuNO4HD` | Each CPU call had one running input; four-H100 smoke was queued for provider capacity. The two-minute corrected-pilot keypoint smoke had previously completed with box mAP50 0.61165 and keypoint mAP50 zero. |
| Demo recording | `ap-I10kS6Lpnx9eGkrORcNqaY` produced one replay-verified 258-step episode on dedicated Volume `rc-modular-demos-20261129-f1`. `ap-J2RZegrVA5wgbsNS4RxlLE` was detached with five containers at 01:33. | The 1k/3k snapshots are pending. Earlier failed pilot error: `IndexError: 2` in remote `Path(__file__).resolve().parents[2]`; the subsequent pilot's child `hit its timeout of 120s`. The fixed full pilot has an accepted episode receipt. |
| Learned smoke / ACT | SmolVLA four-H100 retry `ap-lrgXhz4C4FkGCY9GoiLsG6`, `fc-01M8JES6YCZRDJ9T3555Q3XQEZ`. ACT smoke reached a two-H100 bf16 training step. | The initial SmolVLA four-rank attempt stalled at rendezvous. The retry uses explicit single-node loopback. No 1k-/3k-trained release exists. |

V0's original manager emitted `modal.exception.ClientClosed` during shutdown after explicit cancellation at 01:26:23. The exact errored call was `fc-01M8JECV503RG2DV655CS288WA`. It is separate from the verified surviving manager above. Preserve raw logs and links in the relevant lane files. For every long job, use `modal run --detach` or a deployed function with `.spawn()`, capture the durable child handle and verify it independently after five minutes. Set full training timeout to six hours; use 30–60-minute demo/label shards with two idempotent CPU retries, reserve retry exposure at admission and commit to a Volume after every shard/epoch. Preserve successful prior work. Workspace metering at 01:33 was $33.1752 gross and $0 after credits; caps remain $1,040 gross allocation across lanes and $1,200 global projected stop.

## Earlier decisions and run history

This file replaces the earlier working plan. Follow the user's latest data-first instructions and the supplied rc-modal.zip. Historical experiment results may be reused as evidence after verification, but do not set the current priorities.

## Objective and budget

Generate labelled simulation data and train models on Modal as quickly as practical. Budget $2,000. Stop and report if projected Modal spend exceeds $800. Use Modal secrets for credentials. Target model completion within approximately 90 minutes of launch, subject to measured throughput. Run a bounded two-minute smoke before scaling each job.

## Step 1

Implement exact MuJoCo masks and poses for 13 part classes plus fixture. Export YOLO segmentation and 14 fixture keypoints. Hold one room out of training. Check 20 local frames visually before scaling.

Render approximately 13k scenes across three cameras using the supplied widened profile, 25-seed shards, two CPUs each and max_containers=500. Preserve current and goal views with common parent identity. Start the first training snapshot as soon as 10k valid images exist and retain later shards for v2.

Launch detached segmentation on H100:4, DDP, global batch256,20 epochs, AMP, RAM image caching,640px. Reduce to512px if an epoch exceeds three minutes. Launch detached keypoint training on oneH100,30epochs. Use at least16CPUs, save checkpoints and metrics every epoch and support resume.

## Step 2

After step1 is running, implement and validate simulator-truth expert skills and a successful-only LeRobotv3 recorder with three cameras,20Hz,six joints and gripper,instruction text and absolute commanded joint targets. Preserve exact applied increments and target history so deployment conversion is correct. Verify the actual +2pi J6 discontinuities before changing real data.

Generate approximately3k accepted episodes across the71task matrix using200+workers, with explicit attempted,successful and unsupported counts. Mix the59human demonstrations after audit. Launch ACT on H100:2,30ksteps,bf16 with the largest measured safe batch. SmolVLA remains the optional hedge from the prior speed instruction, H100:4,10ksteps,skip ifACT leads at the first comparison.

## Evaluation and ownership

Use public tasks and team-authored coverage tasks. Preserve held-out parent,room,phrase and seed partitions. Compare checkpoints at approximately30minutes and stop unproductive runs from measured progress. Run the71by8case harness on Modal CPU workers. Final report includes code,jobIDs,ETA,spend,failures and validation metrics.

MOD-LEAD owns rc-modal/,infra/runtime integration and reporting in runtime/modular-integration. Fresh coverage_v2 owns data_pipeline/modular_coverage/ and configs/modular_coverage/ in data/modular-coverage. Fresh perception_v2 owns data_pipeline/modular_perception/ and training/modular_perception/ in learning/modular-perception. Fresh skills_v2 owns evaluation/modular_skills/ in eval/modular-skills-v2. Every agent receives this current plan, reports artifacts and measurements, and writes only its owned paths.

The shared starting code is f9b931eecc4407231d894b8780c8025e2bca1522. The imported organiser pack is60b22acaa2deda6b93b18d8af04e178f62a7c561. Source archive rc-modal.zip has SHA25695d3234b8f72976a1f053ce317825b7287c0b8b4e396b1dcb039481489506244. Keep organiser code unchanged. LocalDocker is paused. Cloud jobs use workspacevikkash27 and Volumerc-data with unique output paths.


## Latest clarification and handoff

The user clarified that old context means the old ACT/FLUX experiment tracks. Those tracks are superseded. The new data-first plan remains active, including a fresh ACT fallback only as specified above.

Execution reached the chat goal token limit before scaling or training. Read HANDOFF_20261129.md for exact artifacts, completed pilots, known defects and the next runnable check. No new GPU jobs are running.

## Coordination on 29 November

The handoff source is checkpointed at `a5d812c` on `runtime/modular-integration` for four isolated worktrees. This checkpoint includes the corrected local split. The previous cloud pilot `ap-rJmcd88vJ1YUYLBo9x9AYy` and prefix `label-pilot-20261129b` remain excluded from every training input.

| Lane | Owner and expected evidence | Acceptance |
| --- | --- | --- |
| A | Label rendering and certification in `mod-label-wave` | New 25-scene pilot, office only in val, hash-verified production shards and valid image counts |
| B | Snapshot and detached trainers in `mod-training-launch` | Eligible 10k snapshot, two real two-minute smokes, job IDs, epoch metrics and checkpoints for each trainer |
| C | Fallback expert and recorder in `mod-expert-recorder` | Measured physics successes, failed-attempt rejection and a LeRobot v3 roundtrip |
| D | Local coverage evaluation in `mod-coverage-harness` | 71 tasks by eight paired seeds, success, precision, steps and failures per task and revision |

Each owner writes `docs/team/modular/lanes/<letter>/CONTEXT.md` in their worktree. A, B and C have the first three worker slots. D's worktree is ready. The coordinator reviews revisions before integrating. Baseline workspace billing was $21.8629 metered, $0 after credits. The Modal inventory showed no active containers. Incremental allocations are $90 for labels and $350 for both training jobs together, including retries. These allocations are upper limits. Check live billing and outstanding reservations against $800 before increasing either. C and D start on local CPUs. Closed-loop scores are pending.

## 01:04 GMT checkpoint

Corrected pilot `ap-zkpbh4gsFNuhSDgFHTNgdM` passed. All 754 file hashes matched. Seven office scenes produced 42 validation frames. The other 18 scenes produced 108 training frames. Production app `ap-AnAGh7Q3pLG8Z2ItIQDxIc` is rendering 497 shards (12,425 scenes). Its committed watermark was 2,850 images in 19 shards, 1,788 train and 1,062 val, zero failures. An ETA for the remaining shards needs sustained committed throughput. The coordinator closed the failed pre-render pilot `ap-lS5oG9l34gJbvcFbRQmihG`. Only the corrected 108/42 pilot is authorised for the two-minute trainer smokes. The first production snapshot must still exceed 10,000 verified images. B owns retrying the pilot smoke mount-path error and publishing the resulting training IDs. Workspace billing at 01:04 was $25.596 metered, $0 after credits. A's forward reservation is below $41; B's initial envelope including both full trainers was below $92. Recheck reservations after retries and stop at $800 projected.

D is running on GPT-6.2 Sol. The preliminary *simulator-truth teacher* baseline gave 26/568 successes (4.58%), with 61 protective stops, 481 unsupported cases and zero runtime errors. This does not score the observation-only submission. D is collecting per-task precision and steps plus both public tasks x four seeds. C is diagnosing the historical public rows and prioritising the deployable scripted policy. The existing recorder produced a native 256-step tray success at full precision and reloaded six pixel-identical views from the v3 dataset on sampled frames. The performance targets are 4/4 on each public task, precision at least 90%, and fewer than 400 steps. An observation-only challenger that beats the matched best may be packaged earlier. Target 03:00 GMT for a baseline package. Subsequent checkpoints follow the current reporting instructions above.

### CLI checks

| Check | Result | Evidence |
| --- | --- | --- |
| Modal profile and secrets | Pass | Profile `vikkash27`, environment `main`. Live container `ap-mvTHpgLO76on7s0RkC6vkZ` verified the nonempty key `HF_TOKEN` from `huggingface` and the nonempty key `black_forest_labs` from `custom-secret`. For BFL jobs bind `custom-secret` and read `os.environ['black_forest_labs']`. The standard key `BFL_API_KEY` is absent. No secret values were printed. |
| Hugging Face login and upload | Pass | Logged in as `vikkash27`. Created an isolated branch in public `vikkash27/reality-check-adaptive-policy`, uploaded a test file, and verified anonymous readback at `8529e7b2f4473c6770f0d7d91e2b63ffe225b9d1`. This commit is an upload test, not a model candidate. |
| GitHub authentication and push | Pass | `gh auth status` succeeded as `vikkash27`; policy repo role ADMIN; actual push to `runtime/modular-integration` succeeded. |
| uv and practice install | Pass | uv 0.12.1, pinned pack 60b22aca, `cd runner && uv sync --group practice` exit 0, `python -m rc_runner.practice --help` exit 0 inside that runner. |
| Docker | Pass | `docker info` returned Docker Desktop server 29.7.2 with 12 CPUs. |

At 01:06 the CLI matrix is fully green. The observation-only public baseline finished 5/8, with 2/8 meeting all three quality gates. Tray went 2/4: the two bolt successes had precision 1.0 in 296 and 194 steps; the washers reached a protective stop at step 184 and a timeout. Fixture went 3/4: one timeout; the successes took 808, 692 and 1,031 steps at precision 0.917, 0.632 and 0.443. These are local results for the prior entrant, with no new leaderboard submission.

## 01:10 GMT operating plan — supersedes the earlier cap and release time

The user raised the stop threshold to **$1,200 projected Modal spend** and moved the first official slot target to **about 04:00 GMT**. Compare the current metered workspace total, outstanding reservations and proposed launches before increasing allocations. Gross lane maximums including retries: A $100, B $350, C $20, D $10, E $80, F $125, G1 $185, G2 $110, G4 $35, H $25. They sum to $1,040 before the workspace starting balance. G3 has $0 until the user explicitly confirms the licence with organisers; only then measure practice /act latency before deciding LoRA. Actual usage lags; unspent reservations are separate from metered cost. Reallocate only within the global stop threshold.

| Lane | Worktree and next deliverable |
| --- | --- |
| A | `mod-label-wave`. Inventory and recover the interrupted original 497-shard production run, certify the first 10k, finish missing shards. V2 adds failure cases. Teammate-supplied Cosmos Transfer or FLUX restyles require the same parent, split and geometry as the source render. |
| B | `mod-training-launch`. Corrected-pilot smokes, production YOLO11s-seg and fixture keypoints, then 11m/l challenger. Select with val mAP and matched manipulation scores. |
| C | `mod-expert-recorder`. Observation-only primary, strategy by start pose, trained localisation, grasp, last-3-cm wrist servo and success/retry. |
| D | `mod-goal-seat`. Infer part to seat from current and goal images, use instruction to cross-check, test unseen combinations. |
| E | `mod-coverage-harness`. Existing runner and historical receipts live in `lanes/D` under the old assignment. Use dedicated Modal CPU workers for 71×8 on each new entrant build; public and held-out panels separately. |
| F | `mod-demo-dagger`. Successful-only 3k LeRobot v3 demos, audit 59 real demonstrations for wrap and action semantics, then DAgger policy visits relabelled by the expert. Do not invent a J6 correction when data show no discontinuity. |
| G1 | `mod-learned-partner`. SmolVLA base, H100:4, bf16, predict 32/serve 16. |
| G2 | `mod-goal-act`. ACT from scratch with goal views, H100:2, offline ResNet18 in /weights, predict 32/serve 16. |
| G4 | `mod-servo-hybrid`. Learned approach/grasp, scripted insertion servo; compare with both constituent policies on the same seeds. |
| H | `mod-release-verification`. Pinned source-only Git tree, public HF revision, organiser selftest and practice. Publish a stronger measured release; target trained perception plus scripted if both public tasks pass, otherwise submit the prepared baseline around the 04:00 slot if training slips. |

Three workers can execute simultaneously in this chat. A/B/C currently own those slots. Other worktrees are prepared; shift slots as detached jobs continue. Learners promote only after beating the observation-only primary on the full 71-task harness, with the 20 held-out combinations reported separately. The teammate owns restyling. Cosmos is limited to transferring appearance for perception augmentation; do not start an alternate policy family.

**Ready baseline**: public source `753637115dd28c9a50d810723d1a7d83cf37e991`, public HF `vikkash27/reality-check-adaptive-policy@3aa6a607cc642162ffb4c6c0946070bb4abf1fed`. All 50 source blobs match the tested export. Organiser v13 ARM64 Docker selftest 10/10, ALL PASS. Native matched public practice 6/8, mean organiser score 67.4243; 3/8 meet all targets. Bolt-to-tray 3/4, mean precision 1.0 and 231 steps on successes. Fixture 3/4, 0.663949 and 843.67. Previous entrant 5/8, mean 55.2843. This release is staged for the hourly slot and has not been submitted. Further official practice verification and the 71-task observation-only evaluation continue. Source and evidence: `evaluation/modular_skills/evidence/public-classical-20261129/`.
