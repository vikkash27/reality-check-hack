# G2 goal-conditioned ACT

Task G2. Input revision `e1648d03cbc4a7f2064ee17f354805fed6b4633a`. Worktree `mod-goal-act`, branch `learning/mod-goal-act`. Owned paths are the G2 additions under `policy/backends/` and `training/modular_imitation/`, plus this lane document. Integration and release remain with the parent. Acceptance is a real two-H100 bf16 fit with a saved optimiser state, exact resume, offline export and separate validation, followed by a matched closed-loop public and team-authored held-out comparison on each promoted export. Use the organiser self-test with the actual snapshot and require `ALL PASS`.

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

## Waiting for production data

No 1,000 or 3,000 eligible F intake has been received, so neither production fit is launched. On receipt, verify the snapshot revision and held-out seal, then launch a unique detached job for each admitted snapshot. Record the returned app/call ID, output path, throughput-based ETA, checkpoint SHA and paired public/team-held-out results here. Smoke weights are excluded. Promotion requires a positive paired held-out improvement and at least 6/8 public successes. G2 makes no official submissions.
