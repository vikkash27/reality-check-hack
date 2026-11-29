# POSE-V1-EXPAND independent acceptance

Task ID: POSE-V1-EXPAND. Human owner: Vikkash. Lane: CORE. Status: DONE.
Input implementation: baf516587c3c2292fa4f4a27697e1741d17e6b54; successor handoff 9b2b0e1efe5a3d4055498133ae02eda8e25f8044. Independent audit owns this folder and B's COMPACT_POSE_HANDOFF release example. Producer/publisher is parallel_pose; B owns training and exporter adoption; integration lead owns release decisions.

## Immutable output

Volume `rc-pose-support-v1`, release `/compact/support-pose-v1-expanded-fanout-20261129a/release.json`, mount `/pose-data`. Exact release SHA256 `f169cbee1411258804dc9252f095fffc1f817c419d6dd9b17ab69d34058e8496`. Final consolidation call `fc-01M8JJBBXGBZEA8S1QSPSKJX05` returned APPROVED; provider result equals independently downloaded release bytes. Second independent release read at 02:38:22 UTC was identical.

All five artifact hashes and byte sizes match the downloaded release. `frames.jsonl` SHA256 `bb5573c7605e577ee9e9cf4d68f04022fb802a45a54facf4922715953ad30552`; `host_metadata.jsonl` `05c4c0223a04c847db8c77811db8bbf8c7fb7a7b15ec8137169aadb55e468aaf`; label-only `labels.tar.gz` `b0f9ad039e99d15cf694895ac46dc8c135af71302f319462309b4e64cafe0bef`. Raw compact readback is `/private/tmp/support-expanded-successor-readback`; large manifests and TAR stay out of Git.

All 800 exact selected parents retain six views: 600 train/3,600 frames and 200 fixed active-val/1,200 frames. All source paths, task/room identities, registry hashes, source cutoff `9fbdeafd…`, parent map `56242588…`, panel `c57ea287…`, code, mesh and parser pins match. No protected-reserve parent or split reassignment was admitted. Old 120-frame release was freshly read and retains SHA256 `9090517fd723184470756d7266ab2edd1108dbc81bc2456618a41a31d8ed98b1`.

## Counts and checks

Pinned Ultralytics 8.4.216 cloud scanner: 4,800 found, zero missing/empty/corrupt. Exact parser source matches the pinned wheel; arguments are keypoint=True, num_cls=4, nkpt=18, ndim=3, single_cls=False. Independent TAR audit checks every declared label hash, safe/unique member, exact 59-value row, host class, keypoint slots and metadata-derived geometry. Host rows: fixture 4,800; bolt_post 4,920; nut_support 3,633; washer_support 5,020. Reprojection maximum 2.2737367544323206e-13 pixels.

Visible instance observations, train/val: bolt tip 876/241; bearing 1,040/288; nut annulus 2,138/903; washer annulus 3,357/1,239. Distinct visible parents respectively 334/102, 386/114, 360/173, 462/153. These totals overlap across anchors and current/goal frames. `role-coverage.json` supplies separate current/goal counts for every anchor.

Actual upright-tip-up visible observations are tip 491/117 and bearing 547/137. Intended goal-host observations are tip 137/28, bearing 91/25, washer 80/8 and nut 0/0. Goal-host flags describe exact task intent, not current physical contact. Generic nut annulus coverage does not establish a nut-on-bolt goal. Current/goal and host orientation are audited from each actual frame.

Eight original RGB/mask pairs were hash-verified and inspected in the contact sheet. All sampled visible anchors reproduce from the exact source mask/camera/physical host and pinned visual mesh within 1e-9 m. An initial local NumPy matmul produced runtime warnings; an independent multiplication/reduction ray kernel produced zero warnings, identical visibility and matching depths for every sample. Both original warnings and resolution are retained in the visual receipt; no production label or source was changed.

Six focused existing support tests passed in `/private/tmp/c-expert-lerobot/bin/python`; no implementation changed. The previous owner's full scaffold check was 283 tests/10 skipped; it was not rerun for this evidence-only successor change.

## Cutover, compute and boundaries

Original corrected CPU call `fc-01M8JHB8H37EE4REWEPRAWNKXY` was intentionally cancelled by the authorised fanout owner after a durable 650 progress boundary. Exact post-cancellation listing preserved 663 committed parents, leaving 137, rather than the earlier estimated 150. Eight separate bounded tail calls completed only those 137; their IDs are in `original-call-cancelled.json` and producer FANOUT receipts. The independent successor did not cancel, respawn or launch compute. Canonical publication is the new fanout root; original prefix files are preserved.

Compact final aggregation ran 40.305800s and finished 2026-11-29T02:34:57.525577+00:00; this excludes the consolidation's preceding label copy, original prefix generation and tail generation. Provider-billed cost is not isolated. Original expansion $1 reservation and separate authorised tail $2 reservation remain with A's ledger; this audit adds no cloud allocation. No GPU, submission or B running-job mutation was performed by this independent lane.

## Reproduction and next owner

Download the five release-pinned compact artifacts, then run `python verify_compact_readback.py READBACK_DIRECTORY PINNED_PARENT_MAP parser-source-readback.json PRODUCER_SOURCE_DIRECTORY`. The exact current readback invocation passed. Source sample audit uses the existing CPU environment and pinned participant mesh path recorded in its script.

B's real pinned PoseTrainer.get_model and CPU forward were separately verified by V0: four classes, 18×3, finite [1,62,8400] on six distinct actual held-out parents. Evidence: `docs/team/modular/lanes/V0/evidence/expansion/rc-v0-pose-head-verified.json` in the integration worktree. This is an untrained architecture check. Actual compatible checkpoint/export, training, accuracy, cold staging and closed-loop performance remain B/ft_pose/integration responsibilities. Existing B staging/GPU jobs retain their inputs.
