# MOD-INPUT-ARCHIVE terminal handoff

Task ID: MOD-INPUT-ARCHIVE
Human owner: Vikkash / integration lead; B owns consumer adoption.
Lane: CORE
Status: DONE
Input revision: 3fa5e0cac2a5a1f5c0ec232bee4d3996f2868db5
Source milestone: 1e344b5 on data/mod-input-archive.
Owned paths: data_pipeline/modular_perception/input_archive.py, focused tests, infra/modal/input_archive.py, ARCHIVE evidence and agreed A budget/evidence contributions.

## Immutable artifact

- Global manifest: `rc-perception-input-archives:/legacy-b-certified456-map56242588-v1-20261129/manifest.json`
- Manifest SHA256: `253b180bc7d970e2892d80062ceb1f1265e833ec8f1a9fc128c474e86e66cf1d`
- Original parent map: `rc-perception-input-archives:/legacy-b-certified456-map56242588-v1-20261129/parent_map.json`; SHA256 `562425888889dda8fe05c43efe29d0d993a473ac02b19f54cb1a9299649c801f`.
- Frozen approval SHA256: `9fbdeafd07f2a88e18de41bae24dcdf1ab910a7e922ce6f539c06f00c673c4bd`.
- Canonical 38,580-frame source inventory SHA256: `762b3b39257cbf48a08cd1d948b570e88c9a194ba49aa7d7ad14040598d41d04`.
- Standalone indexes: `rc-perception-input-archives:/legacy-b-certified456-map56242588-v1-20261129/indexes/ID.json`; exact paths, TAR hashes and sizes are in the global manifest.
- Host metadata/index readback: `/Users/vikkash/.codex/worktrees/mod-input-archive/reality-check-hack/.local/input-archive/readback`.

There are 47 train and four validation uncompressed TARs, each containing 128 whole same-split parents except the final train shard (122) and final validation shard (36). The archive has exactly 6,010 train and 420 active-validation parents: 36,060 train and 2,520 active-validation images per head. Protected reserve and later 497-wave additions are excluded. Total TAR bytes: 11054161920.

Each RGB identity has one regular TAR payload. Extraction creates both native head image paths using POSIX hardlinks. Original segmentation and pose labels are separate regular members with original source paths and hashes. No derived scanner overlay is applied. The legacy segmentation head has 14 classes; legacy pose is the original one-class fixture/14-keypoint schema. The physical support four-class/18-slot release is separate.

## Terminal measurements

Builder call: `fc-01M8JJPA88NVBQ22D277RJVHNQ`.
Builder container: `ta-01M8JJPAS833GCRX7R4VWQ758R`.
Build elapsed: 1363.800 seconds, including shard checkpoints and excluding the final commit/dispatch overhead.
Acceptance call: `fc-01M8JM0CS0WWX451AA11QYFG61`.
Fresh CPU container: `ta-01M8JM0E3NY3BPEV6W346SE8PR`; independently distinct from builder.
First archive read through full extraction, TAR/member SHA checks, alias/inode validation, exact active-parent map and both full head counts: **102.497 seconds**. Target under 180 seconds: True.
Dispatch receipt to function completion: 106.077 seconds.
Dispatch receipt to observed result: 106.153 seconds.
Dispatch receipt is timestamped immediately after spawn acknowledgement; the short enqueue/acknowledgement interval is excluded. The second figure includes result retrieval.

Acceptance used an empty unique ephemeral destination, 8 shard readers, 16 CPU and 16 GiB RAM. No source tree was mounted or traversed. Server storage cache state is unknown. All 115740 payloads and 77160 hardlink aliases passed. The acceptance receipt retains per-shard elapsed time and bytes.

## Verification and exceptions

Independent integration audit PASS: all 51 actual index digests, 115,740 original payload hashes and 77,160 exact alias targets reproduce the frozen inventory. All 4,800 expanded-support RGBs match archive SHA and split (3,600 train / 1,200 val). Receipt: `evidence/independent-index-support-audit.json`.

Ten focused archive tests PASS, including corrupt content/TAR rejection, forbidden paths/links, physical RGB alias sharing, completed-pair verification and recovery without original source rereads. Final `make check` passed 283 tests with 24 skips using the coordinator's stable Python. The pinned participant engine was unavailable. A temporary environment-only tests namespace shim resolved an installed package collision; no product/test source was changed for it. HOLD ALL PASS establishes scaffold plumbing only.

The first launcher relocation import failed and was corrected. A queued input briefly entered corrected reads before explicit cancellation. The next 128-reader build was measured at about 1.1 MB/s; the coordinator approved one cutover. Fresh inventory found no completed or partial TARs to preserve. Both prior calls were terminal before replacement. Replacement used source-directory then parent order, one shard and 16 file readers, checkpointing each closed TAR/index pair; exact layout is `evidence/layout-locality-v2.json`. No rerender, GPU allocation, submission, default-checkout change or active B staging change occurred.

The archive booking remains $5. Its booking-time inclusive A total was $87.1018/$100. The current canonical ledger totals **$89.1018/$100**, leaving **$10.8982** headroom, including the separate $2 Seat tail-fanout reservation. This total is derived under the existing ledger lock as $73.19 prior + $6.9118 repair + $1 relabel + $1 expansion + $5 archive + $2 tail fanout; allocations are unchanged. The booked combined worst-case bound with initial failed-start allowance is $4.27276. Actual shared billed spend is not isolated. B owns adoption at the next authorised run boundary.
