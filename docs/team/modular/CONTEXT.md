# Active Reality Check plan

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
