# G2 goal-conditioned ACT

Task G2. Input revision `e1648d03cbc4a7f2064ee17f354805fed6b4633a`. Worktree `mod-goal-act`, branch `learning/mod-goal-act`. Owned paths are the G2 additions under `policy/backends/` and `training/modular_imitation/`, plus this lane document. Integration and release remain with the parent. Production acceptance starts with a certified immutable 500-demo train snapshot and a single-device bf16 fit with a saved optimiser state, measured losses and an offline export. Promotion also requires frozen validation and a paired closed-loop public and team-authored held-out comparison. Historical two-H100 results below are smoke evidence. Use the organiser self-test with the actual snapshot and require `ALL PASS`.

## Runtime and data

ACT heads start from scratch. ResNet18 starts from the checksum-pinned Torchvision ImageNet V1 file, SHA-256 `f37072fd47e89c5e827621c5baffa7500819f7896bbacec160b1a16c560e07ec`. The export includes that file under `backbone/` with attribution. Inference builds without torchvision pretrained loading and restores the fitted backbone in `policy/model.safetensors`. The checkpoint carries the training-only normalization statistics. Select `policy.backends.goal_act_runtime:GoalACTEntrant` in an isolated candidate manifest. The shared staged baseline entrypoint remains in place.

Six role-labelled views are wrist, left and right at the current state, then wrist, left and right at the goal. Camera-role embeddings prevent vanilla ACT's shared 2D positional encoding from treating those inputs as a permutation. Model input resizes to 320×180. ACT predicts 32 absolute targets and serves up to 16 sequential event actions. The event wrapper anchors at documented `HOME_Q`, updates from the consumed prefix of each previous reply, applies the joint and position limits, then bounds Jacobian travel so the simulator should not rescale the predicted increments. ACT consumes measured proprioception and six visual inputs. The dataset preserves language as episode metadata.

The production gate takes F's immutable LeRobot v3 snapshot, conversion SHA, post-action absolute commanded targets, independent train/validation parents and 20 Hz. The two local recorded examples seeded 2,000,000 and 2,160,000 are smoke-only. Their data and weights are excluded from production and promotion.

## Evidence at 01:28 GMT

- Local LeRobot 0.7 probe passed. Native successful source episode gave 64 real frames and six images per training row. ACT ran two CPU forward/backward steps using real ResNet18 initialization. Loss 91.337 at step 1 and 85.443 at step 2. Reloaded model, optimizer and sampler at step 2, then logged loss 70.967 at step 3. Raw logs are `/private/tmp/rc-g2-cpu-fit.log` and `/private/tmp/rc-g2-cpu-resume.log`.
- The separately recorded validation smoke covered 8 windows and 107 valid action rows. Joint MAE by channel in radians was `[0.214578, 0.320234, 0.041035, 0.410124, 0.000737, 0.205190]`. Wrist current/goal swap changed the output by up to `0.0000943`. This verifies plumbing on a discarded checkpoint. Result is `/private/tmp/rc-g2-cpu-export-validation.log`.
- Offline smoke model SHA-256 `a7ca6cfe4abc01205225c38f903a215ceb956f2ec8de9cc09f20f9c1d2fe8240`, export manifest SHA-256 `d275bbca00cdf33791d6c9f5a30105f396632a995620eb2b4a911234a4b0464a`, local path `/private/tmp/rc-g2-cpu-weights`. Official organiser script in a local checkout with the challenger entrypoint reported `ALL PASS`, 13 passed and one optional FastAPI skip, actual load in 2.0s and one valid 16-row chunk in 78ms. This ran on CPU via importlib, outside the judging image. It gives no closed-loop score. Log `/private/tmp/rc-g2-cpu-selftest.log`.
- Baseline `make check` with the pinned simulator passed the hold contract self-test. Its wider unit suite had one unrelated `tests.test_flux_backend` package-resolution error in the LeRobot virtualenv. Log `/private/tmp/rc-g2-baseline-check.log`.

## Modal jobs

- `ap-DrMILV6F4rtdZN93n4iPX3`, run `g2-smoke-20261129-0126`, source `62ec0bff1a6d7a91f8cfa261634b746a8c828d2f`. Stopped during deployment because the same Volume was mounted at two paths. No GPU fit. Local log `/private/tmp/rc-g2-gpu-smoke-0126.log`.
- `ap-ugENxpOV8q3U4sBQj8JkiV`, run `g2-smoke-20261129-0127`, source `94d51fced49ec086fbe59018fdbfc81d989a02ea`. Remote module hydration failed because Modal imported from `/root`. Zero active tasks and no GPU fit. Local log `/private/tmp/rc-g2-gpu-smoke-0127.log`.
- `ap-bVrvrSOu4M989Sd9AfzFcK`, run `g2-smoke-20261129-0129c`, source `ee294c375aba45d4b49419c92061024d2f692e35`. Detached, one active task at 01:28. Two H100s with 16 CPUs and 64 GiB. Batch 4 per rank, 8 global. Result and final tail pending. Logs `/private/tmp/rc-g2-gpu-smoke-0129c.log`. Durable path `rc-data:/g2-act/g2-smoke-20261129-0129c/`. ETA is within two minutes of container startup after image and GPU scheduling.

Rate `$9.1688/h` for H100:2, 16 vCPUs and 64 GiB. 120 active seconds is $0.31. Each production job is bounded to 5,700 execution seconds plus 600 seconds start allowance, a $16.05 maximum at the observed rate. Both planned runs plus smoke retries are within the $110 lane cap. No resource transfer requested.

## Original 1,000/3,000 intake plan at 01:28 GMT

No 1,000 or 3,000 eligible F intake has been received, so neither production fit is launched. On receipt, verify the snapshot revision and held-out seal, then launch a unique detached job for each admitted snapshot. Record the returned app/call ID, output path, throughput-based ETA, checkpoint SHA and paired public/team-held-out results here. Smoke weights are excluded. Promotion requires a positive paired held-out improvement and at least 6/8 public successes. G2 makes no official submissions.

## Subsequent smoke milestones

- Smoke c proved the pinned runtime, two visible CUDA devices and the two-rank ACT path up to backward. Effective global batch 8 and 51,567,495 trainable parameters. The run hit the 150-second outer timeout at 01:30:50 after importing DataLoader workers, before a committed optimizer checkpoint. Its launch receipt is present at the listed path.
- Smoke d `ap-TXd6syKhA48V3ISzGHrEWv` / `fc-01M8JEV0HEDQ7KW63V6HRJW6TM`, run `g2-smoke-20261129-0131d`, exposed an incorrect nested CLI option. The official tail had `goal_act_cli.py: error: unrecognized arguments: --accelerator.find_unused_parameters=false`. It performed no optimizer step. The invalid fit wrote no numbered checkpoint. Resume consequently reported a missing config through the provider-volume alias. The failed app was stopped at 01:34:32 and had zero active tasks.
- Smoke e `ap-RpSuWrCfEcNCHLQTXOMMeZ` / `fc-01M8JEYZRX7QB5J3E39PCF5WB6`, run `g2-smoke-20261129-0133e`, source `1902aa5258a664402b3b925abf96c2757643d773`. Uses the audited `--accelerator.ddp.find_unused_parameters=false`, zero loader subprocesses, static 127.0.0.1 rendezvous, disabled external network and separate startup allowance. The first training subprocess and the resume share a 120-second budget. Durable path `rc-data:/g2-act/g2-smoke-20261129-0133e/`. Retrieve an official tail with `modal app logs --tail 20 ap-RpSuWrCfEcNCHLQTXOMMeZ | tail -20`.
- A local continuation from step 3 into a new output created step 4 while keeping the previous checkpoint immutable. Loss 66.666 at step 4. Log `/private/tmp/rc-g2-cpu-resume-fresh-path.log`.
- Runtime conversion reproduced each of 614 recorded applied joint increments across both smoke trajectories, with zero discrepancy or extra speed limit. A runtime check on actual offline weights returned 16 actions, advanced the command target by exactly three rows on a three-step request, reproduced repeated replies, and reset on a new episode. Log `/private/tmp/rc-g2-wire-retry.log`.

## Production launch and release checks

F confirmed its dedicated input Volume is `rc-modular-demos-20261129-f1`. Each launch uses the exact eligible F train root, conversion SHA and target episode count from its receipt. A separate frozen val root, when included, must have its own matching provenance hash and parents and seeds disjoint from training.

```sh
RC_ACT_INPUT_VOLUME=rc-modular-demos-20261129-f1 modal run --detach \
  training/modular_imitation/act_modal.py::launch \
  --run-id "$RUN_ID" --code-rev "$SOURCE_SHA" \
  --dataset "/datasets/$F_TRAIN_PATH" --manifest-sha "$F_CONVERSION_SHA" \
  --min-episodes "$EPISODES" --steps 30000 --batch "$BATCH_PER_RANK"
```

The launcher returns one durable app and function call ID. A tagged Modal deployment can dispatch the same worker with `modal.Function.from_name(deployment, 'train').spawn(...)`. The worker rejects launch source revisions that differ from the deployment stamp. It uses a six-hour supervisor limit and a separate 5,700-second hard container budget to enforce the allocation. Checkpoints commit to the Volume at least every 1,000 steps and as frequently as each complete epoch if shorter. The trainer reserves time to publish the latest verified checkpoint when the fit reaches the internal time limit. An interrupted run can resume under a fresh run ID with `--resume-run "$PRIOR_ID"` when source, dataset digest and loader topology match. Use the same call and official tail for a five-minute liveness check. A healthy call continues on its current ID.

Package a fresh isolated source directory, select the challenger entrypoint in its manifest, and run the organiser self-test. Use the team runner documented under `evaluation/modular_skills/COVERAGE.md` with the public and authored holdout manifests. Compare on the same seeds against the current primary, with no smoke datasets or checkpoints admitted. No production eligibility receipt, fit ETA, learned public scores or holdout scores exist yet.


### Verified two-H100 smoke result

The same smoke e call returned `status: passed`. Step 1/2/3 losses were 86.681, 39.761 and 30.291. Gradient norms were measured and nonzero on all three updates. The first training subprocess took 42.55s, exact optimizer and sampler resume took 38.05s, and the total bounded container work took 114.16s. The estimate is $0.2908 active compute at the pinned lane rate. The steady smoke sample took 0.106s for global batch 8 after warmup, with 1.68 GB reported GPU allocation. This small image fixture does not establish video-backed production throughput.

The offline GPU export is `rc-data:/g2-act/g2-smoke-20261129-0133e/weights`, checkpoint `000003`, model SHA-256 `e990ac90dfcef119af85d282f395a024f7b5aab711e404ed29fcd7db82cda271`, manifest SHA-256 `c3947ddcc946303cf80661cea77da396827e4fae8d1d3e90b74e7356da889756`. Fresh offline CUDA reload validated 107 target rows over eight windows from the separate smoke episode. Per-joint MAE in radians was `[0.108767, 0.192757, 0.040567, 0.243059, 0.000353, 0.260031]`. Wrist current/goal swap changed outputs. This comes from a smoke-only checkpoint and no paired manipulation result exists.

Pinned-engine `make check` succeeded with 283 discovered tests and 12 skips using the temporary package namespace shim in `/private/tmp/rc-g2-tests-shim`. Log `/private/tmp/rc-g2-check-pinned.log`.

The same function call returned the completed result at 01:38:25 GMT, five minutes after launch. Model SHA matched and the Volume listed result.json, tail-20.log and weights. The production intake guard passed a compatible metadata check and rejected a deliberately substituted reserved seed. Numbered checkpoint selection preserves mounted paths. Exported files are readable by the runtime UID.

At 01:39 GMT, F started its production source wave. G2 verified intake against F's local published LeRobot H264 aggregate and its actual READY certificate. The 358-frame pilot loaded six 640×360 RGB camera tensors, 32-frame action horizons with padding masks, and the expected state/action semantics. One local four-window PyAV batch took 0.082s. The pilot remains smoke-only. Production requires the exact F READY digest and mounted conversion/provenance hashes.

## Production deployment and exact-image check, 01:45 GMT

Source `b60feb856779715ffa8fd1007dbaaacf542009a6` is pushed and stamped on Modal deployment `rc-g2-goal-act-prod-20261129`, app `ap-IPVO9BVPFEdJ1SdW6zC70O`. The local intake process checks only the F production wave `f-demo-production-20261129-0139` for its 1,000 and 3,000 READY files. It reads the published conversion SHA and exact frame count, records one pending launch and then uses the deployed function to create one durable call. A local duplicate guard and separate run IDs are in place. Receipt directory `/private/tmp/rc-g2-intake`, log `/private/tmp/rc-g2-f-intake-watch.log`. At 01:45 neither production receipt existed and the deploy had no production training call.

The source-only entrant was assembled from `b60feb8` in `/private/tmp/rc-g2-production-source-b60feb8` with the challenger entrypoint above. The 35-file hash manifest SHA-256 is `5e24f5fce91a2e72dc901fa849c2701f488e0b03fd6dd4f2d9f03bc64a2dd1da`. The real GPU smoke checkpoint passed the organiser script in pinned amd64 v13, app `ap-znAUe6ejZE0hgcAHgmfzPk`. The runner loaded the class through `rc_runtime.loader` with a read-only `/weights` mount and blocked network. `ALL PASS`, 16/16. CPU cold load took 44.6 seconds and one sample call took 353ms for 16 actions. Log `/private/tmp/rc-g2-v13-model-check.log`. This is an exact-image preflight on the smoke checkpoint. Paired public and held-out manipulation scores remain pending a trained production checkpoint.

## Capacity update at 01:50 GMT

The integration owner directed that production ACT use one H100 and queue behind the real perception trainer. The old two-H100 production watcher was paused at 01:49:39 with zero launch receipts and no F READY. The successful two-H100 smoke and all its evidence remain immutable. Production now invokes a single LeRobot process on one H100 in bf16, with eight examples per batch and six decoder workers. It retains 16 CPU, 64 GiB, predict 32 and serve 16, and a separate 5,700-second internal cap underneath its six-hour Modal handler. The revised resource rate is $5.2188/hour and the conservative bound is $9.14 per production job including 600 seconds of startup. Single-rank launch construction passed inspection. The first production trajectory run and its measured throughput remain pending. No fresh smoke was run for this capacity adjustment.

Verified updated deploy at 01:51 GMT. Source `1666737507f5790fbe683a8b9d096aa411ed9796`, app `ap-IPVO9BVPFEdJ1SdW6zC70O`, train function `fu-ITsrRap3CqWODy3QchX9MD`, image `im-6r3UsYLwfCkNV2BvLc4BQH`. Modal reported zero backlog, runners and running inputs. Both F READY paths were absent. The old intake process exited cleanly. The prepared one-H100 intake is `/private/tmp/rc-g2-f-intake-one-gpu.py` and remains paused to preserve perception priority.

## First production threshold and scheduling priority

The integration owner added a certified 500-episode F milestone ahead of the 1,000 and 3,000 snapshots. One-H100 production admits all three milestone sizes after the exact versioned READY and training membership checks. G2 starts only after the main YOLO11s segmentation and pose dispatch and fast v0 eight-episode priority are cleared. Production intake remains paused. No additional resources or smoke jobs were launched.

## Allocation fallback

The one-GPU production deployment defaults to H100. The operator may redeploy the same stamped source with `RC_ACT_PRODUCTION_GPU=L4` or `RC_ACT_PRODUCTION_GPU=A10` when the exact qualified production call has spent over five minutes waiting for a device. Verify queue and runner counters and the same call first. Cancel the superseded call and confirm its terminal state before spawning one replacement. Use the exact numbered, committed checkpoint as the resume parent if one exists. Otherwise retain the same certified data and start a fresh run ID. The launch receipt records the requested selector, and the runtime probe records CUDA device names. No fallback work is dispatched before F data certification and perception/v0 priority clearance.

## Current release gates

The integration owner froze a fresh 20-case team-authored gate and the public scoring seeds. Keep those cases and seeds out of demonstrations, DAgger, learner inputs, normalization and checkpoint selection. Use the frozen cases for final candidate evidence. A trained candidate needs at least 6/8 actual public successes, zero protective stops, and at least 4/20 fresh held-out successes. Keep the earlier matched improvement against the primary where applicable. The public baseline primitive lock remains in force. These release criteria do not change the certified 500-episode production intake or the one-device resource and priority rules.

## 500-member intake and dispatch clearance

F froze the raw 500-member production source at 02:11:40.508 GMT. The raw manifest independently verified at SHA-256 `87769a3f3c2e89780d15332f88b6326974ca6238cf10517a310f0a6ecce2b6d7`. It has 500 unique parents and seeds and no frozen evaluation seed overlap. The official E authored-prepared manifest hashes are `4bc43dbf7faae180c9ff885136581897fbde906c6e7e713da3725bd5eb0cc4e6` and `dfd733da53c9f00c02954b0adc7bb69648bf5cf1d37d00360cf0938992f59bb3`. The verified seed union is public 900000–900003 and fresh authored 901107 and 903113.

The integration owner cleared the first 500-member ACT dispatch at 02:15 GMT once F's recovered LeRobot snapshot is readable and certified. The admission watcher checks the READY and conversion hashes, positive LeRobot reload evidence, and exact raw parent, seed and source-archive SHA membership. Deployment `rc-g2-goal-act-prod-20261129` remains pinned to `279bb9edab7a2f179e525411b4a8e7a5e08dd0fc` on one H100. Receipts are under `/private/tmp/rc-g2-intake-one-gpu`. There is no production call as of 02:15. The 1,000/3,000 milestones remain configured, with first-dispatch clearance specific to 500.

## Successor ownership, 02:22 GMT

Vikkash requested a fresh-context handoff through the integration coordinator. The former G2 owner released the write lease. The `/root/act_fresh` successor now owns branch `learning/mod-goal-act`, G2 trainer and runtime paths, and this lane log from input `8f506c5b67a4e75cf63e9dc948299ea581d40d6d`. The sole integration and release owner uses chat `01a2251b-7ca9-73c3-ad5d-f86c77297864`. Acceptance for this handoff remains an exact certified 500-member LeRobot v3 intake, one durable single-device ACT call, and same-call status and device verification after five minutes. For a production checkpoint, preserve measured loss, export and exact-image evidence before the frozen public and held-out comparison.

The handoff identified intake PID `70500`, exec session `95657`, script `/private/tmp/rc-g2-f-intake-one-gpu.py`, log `/private/tmp/rc-g2-f-intake-one-gpu.log`, and receipts `/private/tmp/rc-g2-intake-one-gpu`. At takeover, host process checks found no matching process and the exact exclusive watcher lock was available. No verification or launch receipt existed. The integration coordinator has been notified. The watcher script, 500-only clearance, current Modal deployment and F calls were left as received while confirming provider state.

The coordinator approved reattaching the exact unchanged intake script after reconciling the absent process. Deployment `ap-IPVO9BVPFEdJ1SdW6zC70O`, train `fu-ITsrRap3CqWODy3QchX9MD`, showed zero queued inputs, zero runners and zero running inputs. The receipt directory held no reservation or launch. Detached successor PID `97544` acquired the same exclusive lock, with the existing append-only log and 500-only priority release. No training call was created by the recovery.

New user direction, 02:32 GMT. See /Users/vikkash/Documents/ChatGPT/reality-check-hack/.local/handoffs/models-first-benchmark-0232.md for models-first ordering, immediate ungated 8/20 diagnostic panels, fixed 3-seed paired benchmark vs 7536371 and mandatory human go before any submission.

The watcher remained detached at 02:27:59 GMT, 5m17s after restart. The Volume still listed only `export_calls.json` beneath `accepted-500` and there was no launch reservation. At 02:32:35 GMT, the same 16 exporter calls were all nonterminal. Training runtime, GPU allocation, optimisation and production exports remain pending dataset certification.

At 02:47:43 GMT F observed the first required original converter `fc-01M8JFSD1DYQAHHM7T04D17SSB` complete. Its certified block has 32 episodes, 11,068 frames and 3,537.194s exporter duration. The exact original 20-episode tail `fc-01M8JH54M1T43THF2VRY5HT9G1` allocated at 02:47:20.362 after scheduling delay, with 7,360 frames. F's frame-scaled tail estimate was 03:24–03:28 GMT, conditional on similar throughput. Final 500 READY follows all required blocks and aggregate, so that range is neither final dataset ETA nor launch ETA. Raw 1,000 membership is separately frozen at `ee3890c4fff938a67ae65d2f345bc29ce53b32334b0470669dc04c83488c3bed`; the current dispatch clearance remains for 500 only.

At 02:52:03.741 GMT F verified required original block 1 `fc-01M8JG10TGYDZKQBVA3SPFJGFY` terminal. Modal `FunctionTimeoutError` on `in-01M8JG10TRF8XZYRBW1DHM40NR:1795917120364-0` reported the 3,600-second limit. F retained healthy children and the exact frozen membership. Recovery publisher `fc-01M8JKK231G5MSK4SBJPH1ZKME` started at 02:54:17.258 and spawned only the exact failed lineage `fc-01M8JKK5MXW5MHJGB6H0R739SM` at 02:54:20.872 with a 5,400-second runtime. F's conservative earliest estimate is around 04:00 GMT for block readiness, followed by aggregate. This is conditional. At 02:54:26 ACT watcher PID `97544` was still live and no ACT launch or reservation existed.

F reported at 03:08 GMT that all original 500 full blocks are accounted for. Seven original 32-demo shards certified, producing 224 verified demonstrations. Eight original full blocks reached the 3,600-second limit and have saved replacements. Four replacements were executing at 03:08:24, and four were waiting for base conversion capacity within the existing 16-input limit. The original tail continued. Whole-F500 certification has no measured ETA yet. ACT admission PID `97544` was still alive at 03:08:23 with no launch receipt. The 500-only gate and one-device production deployment remain ready.

The original 20-demo tail certified at 03:26:56.703 GMT, 7,360 frames in 2,344.103 exporter seconds. READY SHA-256 `23171bd3da6c4359734042ea44c1e6db477775b6e72e16dc26da01fedab85606`. At 03:38:09 F verified all eight replacement inputs dispatched with zero backlog, seven containers present and the eighth provisioning. F's current estimated aggregate readiness is 04:40–04:50 GMT if the last 11,795-frame block matches observed per-frame throughput and all remaining conversions and publication succeed. No aggregate call or dataset READY is committed at this point. ACT admission still has no launch reservation or GPU usage.
