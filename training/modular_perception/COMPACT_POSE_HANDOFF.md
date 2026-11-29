# Compact physical-support pose consumption

B owns model training and dispatch. This consumer uses the producer's `physical-support-pose-compact-v1` release and the fixed parent map with SHA256 `562425888889dda8fe05c43efe29d0d993a473ac02b19f54cb1a9299649c801f`.

## Node entrypoint

Include `compact_pose_staging.py`, `ssd_staging.py`, `parent_split.py` and the fixed parent map in B's image. Mount `rc-data` read-only at `/data` and `rc-pose-support-v1` read-only at `/pose-data`. Supply the producer's exact release SHA from its final receipt.

```sh
python -m training.modular_perception.compact_pose_staging \
  --release /pose-data/compact/support-pose-v1-expanded-20261129a/release.json \
  --release-sha256 PRODUCER_RELEASE_SHA256 \
  --parent-map /app/parent_split.json \
  --destination /tmp/rc-support-pose-v1-RELEASE_ID \
  --workers 16
```

The returned dataset directory contains `pose/images/train`, `pose/images/val`, corresponding `pose/labels` folders, `pose/data.yaml`, train/val text lists, a verified image index, frame lineage and `model_data_contract.json`. YOLO's image-to-label path replacement resolves each image to its expanded label on the same node. Every RGB and label payload has a checked SHA256. The original release and source frame-index bytes are retained verbatim, alongside the selected frame index and pinned host metadata.

The Python API is `stage_compact(release_path, destination, parent_map_path, expected_release_sha256=..., ...)`. An optional `train_parent_ids` list selects a training subset within that release. Every variant retains all release validation parents. Reusing the same destination requires an identical release and training selection. A changed release or panel requires a distinct dataset identity and job record.

## Release contract

`release.json` pins `frames`, `labels_archive` and `host_metadata`, each containing `path` and `sha256`. It declares classes, keypoint names, shape, image/parent counts, source approval SHA, parent-map SHA and panel-plan SHA. Status is `VALIDATED` or `APPROVED`.

Each frame declares parent, task, room, split, current/goal role, camera, original source RGB Volume/path/SHA, expanded label Volume/path/SHA and a zero-based host-metadata line reference. Every selected parent retains all six views. The label archive contains exactly the declared `labels/SPLIT/STEM.txt` members. Links, traversal, undeclared files, missing files, duplicate rows, invalid host slots and nonfinite coordinates cause an error.

The expanded panel is planned as 600 training and 200 validation parents, or 3,600/1,200 images. Its panel-plan SHA is `c57ea287c968f2c1da1865a26bcdfc7bf17c874f8cb768ff27420f5143104228`. The 200 validation parents are a fixed subset of the official 420. The consumer checks the final producer counts and assignments before publishing the local dataset.

## Model and exporter metadata

Class order is `fixture`, `bolt_post`, `nut_support`, `washer_support`. Shape is `[18, 3]`. Slots 0–13 retain the fixture order. Slots 14–17 are `bolt_tip`, `bolt_under_head`, `nut_top_center`, `washer_top_center`. A fixture uses slots 0–13, a bolt host uses 14–15, a nut uses 16 and a washer uses 17. Other slots have visibility zero.

Use the staged pose YAML to construct the four-class, 18-keypoint model. Disable reflection augmentation. The expected raw YOLO prediction width is 62 channels, from four box values, four class values and eighteen three-value keypoints. Actual model/export shape still requires B's model verification.

The current B exporter has a one-class fixture expectation and reads fourteen keypoint names from original shard metadata. For this data schema, it must read class names and keypoint names from `model_data_contract.json`, preserve that contract with the checkpoint/export, and emit a class-aware decoder descriptor. The staged index carries `data_schema`, release hash, class/keypoint names and fixed validation-parent hash for this branch.

## Local verification

The bounded functional check reused the existing validated 120-frame release with its real expanded labels and byte-identical RGB. It staged 120 images and 120 labels, 54 train/66 validation, checked every payload and metadata digest, confirmed YOLO path derivation, checked four-class/18-slot YAML, and preserved the same eleven validation parents when reducing training to three parents. A second staging pass reproduced the index hash. Source decoding and label generation stayed with the producer.

Evidence is `docs/team/modular/lanes/V0/evidence/compact-pose-staging-local-check.json`. These measurements validate local transport and schema handling. Final expanded-panel readback and actual model performance remain separate evidence.
