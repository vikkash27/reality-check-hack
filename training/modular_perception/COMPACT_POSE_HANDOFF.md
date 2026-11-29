# Compact physical-support pose consumption

B owns model training and dispatch. This consumer uses the producer's `physical-support-pose-compact-v1` release and the fixed parent map with SHA256 `562425888889dda8fe05c43efe29d0d993a473ac02b19f54cb1a9299649c801f`.

## Node entrypoint

Include `compact_pose_staging.py`, `ssd_staging.py`, `parent_split.py` and the fixed parent map in B's image. Mount `rc-data` read-only at `/data` and `rc-pose-support-v1` read-only at `/pose-data`. Supply the producer's exact release SHA from its final receipt.

```sh
python -m training.modular_perception.compact_pose_staging \
  --release /pose-data/compact/support-pose-v1-expanded-fanout-20261129a/release.json \
  --release-sha256 f169cbee1411258804dc9252f095fffc1f817c419d6dd9b17ab69d34058e8496 \
  --parent-map /app/parent_split.json \
  --destination /tmp/rc-support-pose-v1-f169cbee14112588 \
  --workers 16
```

The returned dataset directory contains `pose/images/train`, `pose/images/val`, corresponding `pose/labels` folders, `pose/data.yaml`, train/val text lists, a verified image index, frame lineage and `model_data_contract.json`. YOLO's image-to-label path replacement resolves each image to its expanded label on the same node. Every RGB and label payload has a checked SHA256. The original release and source frame-index bytes are retained verbatim, alongside the selected frame index and pinned host metadata.

The Python API is `stage_compact(release_path, destination, parent_map_path, expected_release_sha256=..., ...)`. An optional `train_parent_ids` list selects a training subset within that release. Every variant retains all release validation parents. Reusing the same destination requires an identical release and training selection. A changed release or panel requires a distinct dataset identity and job record.

## Release contract

`release.json` pins `frames`, `labels_archive` and `host_metadata`, each containing `path` and `sha256`. It declares classes, keypoint names, shape, image/parent counts, source approval SHA, parent-map SHA and panel-plan SHA. Status is `VALIDATED` or `APPROVED`.

Each frame declares parent, task, room, split, current/goal role, camera, original source RGB Volume/path/SHA, expanded label Volume/path/SHA and a zero-based host-metadata line reference. Every selected parent retains all six views. The label archive contains exactly the declared `labels/SPLIT/STEM.txt` members. Links, traversal, undeclared files, missing files, duplicate rows, invalid host slots and nonfinite coordinates cause an error.

The independently accepted expanded panel has 600 training and 200 validation parents, or 3,600/1,200 images. Its panel-plan SHA is `c57ea287c968f2c1da1865a26bcdfc7bf17c874f8cb768ff27420f5143104228`. The 200 validation parents are a fixed subset of the official 420. The consumer checks the final producer counts and assignments before publishing the local dataset.

## Model and exporter metadata

Class order is `fixture`, `bolt_post`, `nut_support`, `washer_support`. Shape is `[18, 3]`. Slots 0–13 retain the fixture order. Slots 14–17 are `bolt_tip`, `bolt_under_head`, `nut_top_center`, `washer_top_center`. A fixture uses slots 0–13, a bolt host uses 14–15, a nut uses 16 and a washer uses 17. Other slots have visibility zero.

Use the staged pose YAML to construct the four-class, 18-keypoint model. Disable reflection augmentation. The expected raw YOLO prediction width is 62 channels, from four box values, four class values and eighteen three-value keypoints. V0's verified CPU model construction and forward are recorded below; the actual trained export still requires B's verification.

The current B exporter has a one-class fixture expectation and reads fourteen keypoint names from original shard metadata. For this data schema, it must read class names and keypoint names from `model_data_contract.json`, preserve that contract with the checkpoint/export, and emit a class-aware decoder descriptor. The staged index carries `data_schema`, release hash, class/keypoint names and fixed validation-parent hash for this branch.

## Local verification

The bounded functional check reused the existing validated 120-frame release with its real expanded labels and byte-identical RGB. It staged 120 images and 120 labels, 54 train/66 validation, checked every payload and metadata digest, confirmed YOLO path derivation, checked four-class/18-slot YAML, and preserved the same eleven validation parents when reducing training to three parents. A second staging pass reproduced the index hash. Source decoding and label generation stayed with the producer.

Evidence is `docs/team/modular/lanes/V0/evidence/compact-pose-staging-local-check.json`. These measurements validate local transport and schema handling. Final expanded-panel readback and actual model performance remain separate evidence.


## Expanded release independent acceptance

Final producer release is `rc-pose-support-v1:/compact/support-pose-v1-expanded-fanout-20261129a/release.json`, SHA256 `f169cbee1411258804dc9252f095fffc1f817c419d6dd9b17ab69d34058e8496`. The command above pins this exact four-class/18-slot release. Consolidation `fc-01M8JJBBXGBZEA8S1QSPSKJX05` returned APPROVED. Producer parallel_pose owns canonical publication and B notification; the data successor performed independent acceptance.

Independent fresh readback passed every compact artifact hash/size, all 4,800 TAR labels and metadata-derived host rows, exact 800 selected parents/six-view grouping, source/split/panel/code/mesh/parser pins, visibility proofs and every recomputed counter. Scanner is 4,800 found/0 missing/0 empty/0 corrupt under unchanged Ultralytics 8.4.216 pose arguments for 4 classes and 18×3 keypoints. Eight source RGB/mask visual checks passed with current and goal roles represented. Second release read remained byte-identical. The old 120-frame release is unchanged.

Audit evidence is `/Users/vikkash/.codex/worktrees/mod-seat-labels/reality-check-hack/docs/team/modular/lanes/POSE_V1/expansion/independent-audit/README.md`, with machine-readable `independent-readback.json`, `role-coverage.json`, `visible-samples-readback.json` and `release-stability.json`. Full compact bytes are retained locally at `/private/tmp/support-expanded-successor-readback` and remotely under the immutable release root.

Visible train/val observations are tip 876/241, bearing 1,040/288, nut 2,138/903 and washer 3,357/1,239; distinct visible parents 334/102, 386/114, 360/173 and 462/153. Actual upright-tip-up counts are tip 491/117 and bearing 547/137. Goal-host counts are intended task relations, not measured current contact; nut goal-host support is absent. Detailed current/goal, orientation and goal-role counts are in the audit receipts.

V0 independently used the real pinned PoseTrainer.get_model to construct the separate YOLO11s pose head and run six distinct held-out RGBs on CPU: four classes, 18×3, finite [1,62,8400]. Receipt `/Users/vikkash/.codex/worktrees/modular-integration/reality-check-hack/docs/team/modular/lanes/V0/evidence/expansion/rc-v0-pose-head-verified.json`. This is an untrained architecture/forward check. B/ft_pose own compatible checkpoint/export adaptation and training; model accuracy, full expanded on-node staging speed and closed-loop benefit remain unmeasured by this data lane. No GPU training or submission was launched by this independent audit.
