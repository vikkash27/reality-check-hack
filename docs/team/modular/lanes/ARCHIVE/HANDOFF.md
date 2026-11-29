# MOD-INPUT-ARCHIVE fresh-owner handoff

Saved 2026-11-29T02:22:27.481491+00:00. Ownership was transferred at the parent's request. Archive implementation and cloud dispatch have stopped. Active B and Seat jobs were left running.

## Exact tree and implementation state

Worktree `/Users/vikkash/.codex/worktrees/mod-input-archive/reality-check-hack`, branch `data/mod-input-archive`, input HEAD `3fa5e0cac2a5a1f5c0ec232bee4d3996f2868db5` from current `runtime/modular-integration`. It was clean before this handoff file. No archive builder, consumer, launcher, test file or archive payload has been implemented or spawned yet.

Planned owned source paths are `data_pipeline/modular_perception/input_archive.py`, `infra/modal/input_archive.py`, focused tests alongside the builder, and this ARCHIVE lane. B/training owns consumer adoption. Default checkout and active B source/staging retain their existing state.

Baseline passed seven label/eligibility tests using `/Users/vikkash/.codex/worktrees/255d/reality-check-hack/.local/moondream/venv/bin/python`. The older Downloads engine venv used in earlier work has since disappeared. Local free disk measured 6.6 GiB, so keep all RGB/archive payloads remote.

## Coordination and frozen interface

Canonical full contract `/Users/vikkash/.codex/worktrees/mod-label-wave/reality-check-hack/docs/team/modular/lanes/A/ARCHIVE_CONTRACT.md`. It is currently untracked in that existing A tree. An ownership/interface pointer was appended to `/Users/vikkash/.codex/worktrees/mod-training-launch/reality-check-hack/docs/team/modular/lanes/B/CONTEXT.md`. The training helper agent confirmed it would start no duplicate archive job and acknowledged the legacy archive format. Latest B context stated there was no provided production archive. Check again before launching in case ownership changed.

Pins are approval `9fbdeafd07f2a88e18de41bae24dcdf1ab910a7e922ce6f539c06f00c673c4bd` and frozen parent map `562425888889dda8fe05c43efe29d0d993a473ac02b19f54cb1a9299649c801f`. Include exactly 6,010 train plus 420 active-val parents, all six camera/role frames each, totalling 38,580 unique RGB identities. The 4,970 protected-reserve parents stay outside the archive. Later 497-wave parents stay outside this cutoff.

Frozen layout is 128 whole parents per split-specific shard, giving 47 train and four validation shards. Use uncompressed tar for existing PNG bytes. Every TAR member is regular and prefixed `shards/SHARD_ID/`. First member is `manifest.json`, with a pinned index SHA. Store `rgb/STEM.png` once and original labels at `segment/labels/SPLIT/STEM.txt` and `pose/labels/SPLIT/STEM.txt`. JSON aliases name `HEAD/images/SPLIT/STEM.png` and the same-shard shared RGB target. Create aliases with validated `os.link` after RGB integrity passes. Native YOLO images-to-labels topology must hold. TAR symlink/hardlink entries and unrestricted extractall are outside this interface.

Global manifest pins approval/map, complete counts, head schemas and per-TAR URI/SHA/bytes/counts plus index URI/SHA. Each index records per-file SHA/bytes, original source/hash, parent/split/role/view and alias targets. Optional derived labels are additional members keyed by head, original-label SHA, transformation SHA and derived SHA, with source RGB SHA lineage. Preserve original labels.

## Inputs and reusable code

Approval file `/Users/vikkash/.codex/worktrees/mod-label-wave/reality-check-hack/docs/team/modular/lanes/A/evidence/production-approval-certified456-20261129T0139.json`.

Parent map `/Users/vikkash/.codex/worktrees/mod-v0-training/reality-check-hack/docs/team/modular/lanes/V0/evidence/parent-split-certified68400-val2520-v1.json`. Its top-level `sources` maps 456 logical shard paths to manifest hashes. Individual parent metadata has no `source_manifest_sha256` field.

Cached verified metadata for all 497 shards is already local under `/private/tmp/labels-final-metadata/frames/labels-corrected-wave-20261129a/eval/`. It contains manifest/records/task JSON only, about 535 MB. Filter it strictly by the 456 approval and fixed map. Avoid downloading the RGB pool. A small reference plan can be generated locally and bundled into the CPU builder image. The source Volume is `rc-data`, mounted read-only at `/source` with logical `/data/...` paths remapped safely.

Existing B reference/layout logic `/Users/vikkash/.codex/worktrees/mod-training-launch/reality-check-hack/training/modular_perception/{image_index,ssd}.py`. Its image-index validation chooser is independently computed, so apply the exact supplied parent map instead. Reusable fixed-map guards are in `/Users/vikkash/.codex/worktrees/mod-v0-training/reality-check-hack/training/modular_perception/{parent_split,ssd_staging}.py`.

## Reserved budget and job bounds

Canonical ledger `/Users/vikkash/.codex/worktrees/mod-label-wave/reality-check-hack/.local/modular-v2/a-budget-ledger.json`, lock sibling `a-budget-ledger.lock`, guarded by fcntl. Archive reservation key `perception-input-archive-v1-20261129` already reserves $5. Do not reserve it again. Receipt `/Users/vikkash/.codex/worktrees/mod-label-wave/reality-check-hack/docs/team/modular/lanes/A/evidence/input-archive-budget-receipt.json` is untracked. A total is $87.1018/$100 with $12.8982 headroom.

Build bound is one 8-CPU/8-GiB container, 3,600 seconds, two retries, 900-second startup allowance per attempt and 25 percent margin, worst case $2.0682. Acceptance permits at most two sequential fresh 16-CPU/16-GiB containers, 1,800 seconds each, zero retries, 900-second startup allowance and margin, total $1.65456. Storage/metadata reserve $0.50. Combined bound $4.22276 within $5. No archive cloud job, app, output Volume or function-call ID exists yet. Proposed dedicated output name `rc-perception-input-archives` has not been created or checked for collision.

## Acceptance required

Use a fresh CPU container and empty ephemeral destination, separate from active B GPUs/SSDs. Start the clock before archive storage reads, stream-hash every TAR blob from dedicated read-only archive Volume, validate paths/member payloads and create POSIX aliases. End after full validated counts and exact parent-map checks for both heads. Skip a second traversal of the original source tree. Record bytes, elapsed components, full coverage and cache status. Server-side storage cache state may be unknown even on a fresh container. Target is under 180 seconds. Report an actual miss and one bounded improvement if needed. Build time is separate.

## Side task already reconciled

Seat's first expansion call `fc-01M8JH5R355RGR4CDMXMF41D9Q` failed before processing a parent because its code expected a per-parent source-manifest field. Corrected call `fc-01M8JHB8H37EE4REWEPRAWNKXY` was launched by Seat at 02:15:04. Approved panel remains `c57ea287c968f2c1da1865a26bcdfc7bf17c874f8cb768ff27420f5143104228`, registry is `c68b29804b815ca851cd7a8378d40901c6a72e18275927f0b16c8afa65dbf12a`. Prior-attempt reserve $0.05 plus next full $0.641975 gives $0.691975 within existing $1. Ledger updated, no extra Seat reservation. Reconciliation receipt is untracked in old A tree at `evidence/seat-v1-expansion-relaunch-admission.json`. Seat owns this active job.

## Next command

From this tree run `cat /Users/vikkash/.codex/worktrees/mod-label-wave/reality-check-hack/docs/team/modular/lanes/A/ARCHIVE_CONTRACT.md`, then implement the listed builder/test/launcher paths. There is no existing archive-build command to resume. Before cloud launch, recheck shared B ownership and use the already reserved $5. Parent owns external progress communication.
