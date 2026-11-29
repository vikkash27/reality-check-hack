# Stage the frozen legacy archive on a subsequent B node

Mount `modal.Volume.from_name("rc-perception-input-archives").read_only()` at `/archives` in the next authorised B job. Use the archive module from the `data/mod-input-archive` branch. Source staging requires no original rc-data mount.

```python
from data_pipeline.modular_perception.input_archive import accept
receipt = accept(
    "/archives/legacy-b-certified456-map56242588-v1-20261129",
    "/tmp/legacy-b-certified456-map56242588",
    workers=8,
    expected_manifest_sha="253b180bc7d970e2892d80062ceb1f1265e833ec8f1a9fc128c474e86e66cf1d",
)
# Native YOLO configs:
# /tmp/legacy-b-certified456-map56242588/segment/data.yaml
# /tmp/legacy-b-certified456-map56242588/pose/data.yaml
```

The destination must be new. This validates all TAR objects and payloads while extracting, creates native image hardlinks, verifies every active parent and emits full head image lists/configs. Keep the expected manifest digest pinned to the value above. The legacy pose schema is one fixture class and 14 keypoints; the four-class/18-slot physical-support data is separate. Existing live B jobs retain their launch inputs.

Independent integration verification reproduced all 51 index digests, 115,740 original payload hashes and 77,160 exact alias targets. It also matched all 4,800 expanded-support RGB hashes and splits (3,600 train / 1,200 validation). The fresh independent CPU container passed the complete 11,054,161,920-byte archive in 102.497 seconds from first archive read through full integrity; dispatch receipt to observed result was 106.153 seconds. Server storage cache state is unknown. Receipts are in `evidence/acceptance-result-1.json` and `evidence/independent-index-support-audit.json`.
