# Expanded support-pose job handoff

The cloud job continues. This worker ceased writes and monitoring after publishing this handoff, at the user's request. Attach to the same call. No cancellation or new launch is required.

## Exact state

- Worktree `/Users/vikkash/.codex/worktrees/mod-seat-labels/reality-check-hack`, branch `data/mod-seat-labels`.
- Producer implementation is pushed as `baf5165`. This handoff adds evidence only.
- App `rc-physical-support-labels-v1`, app ID `ap-XfXt2Jwi0PgKkKLY60sWm3`.
- Function `expand_compact`, deployed and invoked with `Function.spawn()`.
- Current call `fc-01M8JHB8H37EE4REWEPRAWNKXY`, spawned 02:15:04 UTC.
- Current container observed earlier `ta-01M8JHB9BPMDW71CH78XXHH65R`.
- Last independent provider read at **02:21:05 UTC** returned **RUNNING**. Last committed progress was **200/800 parents**, 1,200 frames, elapsed 287.30 seconds. Snapshot `expansion/fresh-owner-state.json`.
- Initial measured throughput projected completion around 02:33–02:35 UTC. This is an estimate from the first 200 parents.
- Bounds are 2 CPU, 4 GiB, one container, 3,600-second invocation timeout, 900-second startup timeout, two retries. Per-parent receipts reuse completed labels on retry.

## Budget and the earlier red call

A reserved **$1** under `seat-v1-expansion-4800-20261129`, with receipt `/Users/vikkash/.codex/worktrees/mod-label-wave/reality-check-hack/docs/team/modular/lanes/A/evidence/seat-v1-expansion-budget-receipt.json`. A total reservation is $82.1018/$100, headroom $17.8982.

The first call `fc-01M8JH5R355RGR4CDMXMF41D9Q` and its automatic retries are terminal. It processed zero expansion parents. It failed because the reduced split metadata keeps source hashes in its top-level `sources` map, while the first implementation looked for per-parent hash fields. The corrected producer explicitly pins that source registry and derives record/task hashes from each approved shard manifest. Its input panel is unchanged.

First-call allocated-wall upper bound was 89.807 seconds, maximum CPU/RAM estimate $0.00394 including 25% margin. A approved $0.05 conservative prior-attempt allowance plus $0.641975 full corrected-call worst case, combined **$0.691975 within the same $1**. No duplicate live call exists. Terminal receipt, last 20 log entries and reconciliation are in `expansion/first-call-terminal.json`, `first-call-last20.log` and `retry-cost-reconciliation.json`.

## Inputs and selection

- Original source Volume `rc-data` is mounted **read-only** at `/data`.
- Output is existing v2 Volume `rc-pose-support-v1` mounted `/pose-data`.
- Run root `/pose-data/compact/support-pose-v1-expanded-20261129a`.
- Selected panel `expansion/panel-plan.json`, SHA256 `c57ea287c968f2c1da1865a26bcdfc7bf17c874f8cb768ff27420f5143104228`.
- Source manifest registry `expansion/source-manifests.json`, SHA256 `c68b29804b815ca851cd7a8378d40901c6a72e18275927f0b16c8afa65dbf12a`.
- Full certified source approval SHA256 `9fbdeafd07f2a88e18de41bae24dcdf1ab910a7e922ce6f539c06f00c673c4bd`.
- Frozen B split `/Users/vikkash/.codex/worktrees/mod-v0-training/reality-check-hack/docs/team/modular/lanes/V0/evidence/parent-split-certified68400-val2520-v1.json`, SHA256 `562425888889dda8fe05c43efe29d0d993a473ac02b19f54cb1a9299649c801f`.
- Exactly **600 original training parents / 3,600 frames**, all 51 held-in tasks and 153 task/room strata.
- Exactly **200 of B's existing 420 active validation parents / 1,200 frames**, all 71 tasks and 131 task/room strata. No reassignment and no protected-reserve images.
- Selection includes all two active washer-on-M30-bolt validation parents and all three active washer-then-M30 validation parents. M24 washer-on-bolt remains held out, with four selected validation parents and no training parent.
- Source RGB is referenced, hashed and scanned from a bounded one-frame temporary buffer. No RGB copying into the dataset, rerendering, GPU or watcher occurs.

A independently reviewed the exact panel and resource admission. Its report is `mod-label-wave/docs/team/modular/lanes/A/evidence/seat-v1-expansion-panel-review.json`.

## Producer and proof

Files are `data_pipeline/modular_perception/support_relabel.py`, `support_compact.py`, and the `expand_compact` function in `rc-modal/rc_seat_labels.py`.

Physical support visibility uses original instance masks, saved camera matrices and actual host poses. A first-hit ray against the pinned visual mesh verifies self-occlusion and target depth within 3 mm. It also requires an outward camera-facing face and two solid host probes. A solid bolt tip requires its centre on the visible host surface. All 120 previous renderer-depth-validated frames were compared first, with exactly 451 matching classifications, zero changes: 309 visible, 139 occluded, three out of frame. See cloud `baseline-comparison.json` and local `/private/tmp/support-expanded-baseline.json`.

Pinned meshes match the complete original renderer asset digest `ba7067cefd0afc47b7e692047dd2a78d6e060a99c98c6559df335e1e4d9fe095`. Proof `expansion/mesh-source-attestation.json`.

The separate head is **18×3 keypoints, four classes**, with classes fixture, bolt_post, nut_support, washer_support. The original fourteen fixture slots are followed by bolt_tip, bolt_under_head, nut_top_center and washer_top_center. All expanded image/label pairs run through unchanged Ultralytics **8.4.216** parser functions with `keypoint=True,num_cls=4,nkpt=18,ndim=3,single_cls=False`. Exact parser module hash is included in the release. Parser corruption or warnings stop approval and preserve `scanner_failure.json`; no frame is silently omitted.

Every host sidecar includes physical orientation (`upright_tip_up`, `upright_head_up`, `lying`, `tilted`, or ring `flat`/`edge`), exact task `on` relations and `goal_contact_host`. The goal-host flag identifies an intended task relation, not proof of current physical contact. Final counts distinguish generic visible class hosts, actual orientation, intended contact hosts and distinct visible parents per anchor. A visible tip on a flat bolt is not counted as an upright post. The source tasks contain no nut-on-bolt contact goal, so generic nut annulus coverage does not establish that task.

Local checks passed **283 tests, 10 skipped**, using `/Users/vikkash/.codex/worktrees/255d/reality-check-hack/.local/moondream/venv/bin/python`. Log `/private/tmp/support-expanded-make-check.log`. Six focused compact geometry/provenance tests also passed.

## Readback and completion

Use the existing Modal CLI or interpreter `/Users/vikkash/.local/pipx/venvs/modal/bin/python`. No new CPU job is needed.

```python
import modal
call = modal.FunctionCall.from_id('fc-01M8JHB8H37EE4REWEPRAWNKXY')
result = call.get(timeout=0)  # TimeoutError means still running
```

A terminal provider return still requires `result['status'] == 'APPROVED'`. A deterministic input failure returns `FAILED_INPUT` or `FAILED_BASELINE`, with exact evidence. Do not treat that as a released dataset.

```sh
modal app logs ap-XfXt2Jwi0PgKkKLY60sWm3 --function-call fc-01M8JHB8H37EE4REWEPRAWNKXY --tail 20 --timestamps
modal volume get rc-pose-support-v1 /compact/support-pose-v1-expanded-20261129a/progress.json /private/tmp/support-expanded-progress.json
modal volume get rc-pose-support-v1 /compact/support-pose-v1-expanded-20261129a/release.json /private/tmp/support-expanded-release.json
```

`release.json` appears only after all 800 parents and packaging complete. `frames.jsonl` and `host_metadata.jsonl` are partial until that receipt exists. Final artifacts are label-only `labels.tar.gz`, `frames.jsonl`, `host_metadata.jsonl`, `panel-plan.json` and baseline proof. The release pins SHA256 and byte sizes for all compact artifacts, class/keypoint order, source/split hashes, counts, meshes and parser. It contains `images`, `parents`, `counts` and `scanner` aggregates. Every frame has original source RGB path/SHA, derived label path/SHA, parent/split, and integer zero-based `host_metadata_ref`.

After completion, download only compact artifacts, hash-check them and stream metadata for counts. Keep remote RGB remote except a few bounded representative visual samples. Local disk was 6.1 GiB free at 02:19. Original 120-pair local fixture exists under `/private/tmp/seat-v1-scanner-pairs` if needed.

## B integration and remaining deliverable

Consumer owner `/root/training` prepared `/Users/vikkash/.codex/worktrees/mod-v0-training/reality-check-hack/training/modular_perception/compact_pose_staging.py`, pushed as `f1de228` and `565c015`. It accepts the final pinned release hash, verifies all archive/index/source hashes, and writes ordinary SSD `pose/images` + `pose/labels` + four-class/18-point YAML. Local transport test passed on the old 120-pair fixture. This consumer owns B's integration. Notify B through `mod-training-launch/docs/team/modular/lanes/B/CONTEXT.md` with the final release path and SHA after validation. No pose model is launched by this data lane.

Remaining work is attach to the same call, verify terminal APPROVED and all 4,800 scanner results, preserve the final immutable release and exact actual visible/contact/orientation counts, validate a few source-bound visible cases, publish its hash to B, and push final evidence. All generation, budget and source ownership decisions are already recorded above.
