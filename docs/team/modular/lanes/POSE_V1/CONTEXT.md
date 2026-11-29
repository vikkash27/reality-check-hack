# Physical support pose v1

Task DATA-POSE-V1, Vikkash owner. Input a24ce204e569366897d6d7cb15fb26e77d23b10f. Owned files are optional support pose capture, its validation, single bounded CPU batch entrypoint and this lane. The original 14-landmark path remains the default. This work adds a separate `pose_support` dataset.

The fixed keypoint order is the original fourteen fixture landmarks followed by `bolt_tip`, `bolt_under_head`, `nut_top_center`, `washer_top_center`. Shape is `[18, 3]`. Classes are `fixture`, `bolt_post`, `nut_support`, `washer_support`. A row belongs to one visible physical host bounding box. Unused keypoints have visibility zero. Host identity, role, asset, body rotation/position, local/world point and surface normal are retained in every sidecar. Bolt body +X points toward its head, so the tip and under-head faces use outward -X. Nut and washer top annuli use the body face whose normal has positive world Z. These labels retain the host's actual orientation. A standing bolt is the physical post in the present pack.

A visible physical support requires the outward face normal toward the camera and at least two solid annulus probes matching that host's instance mask and rendered depth within 3 mm. A directly visible bolt tip additionally requires its centre pixel on the same host surface. Centres over holes can label a visible surrounding annulus only when these physical probes pass. All labels use their own per-role `MjData`, calibration and depth.

The production batch is `support-pose-v1-20261129a`, single function `render_batch`, call `fc-01M8JFZQEQ63AR99B5PEHER1J3`, app `ap-XfXt2Jwi0PgKkKLY60sWm3`. It uses 2 CPU, 4 GiB, one container maximum, 1,800-second timeout, two retries and a prebooked $1 inclusive ceiling. No GPU is used. The source Volume rc-data is read-only. Output Volume rc-pose-support-v1 is v2 and mounted at /pose-data. Completed immutable shards are reused on retry.

Twenty previously certified parents yield 120 images, with 9 training and 11 active validation parents. All six views/roles stay together. Selection is from revised split `562425888889dda8fe05c43efe29d0d993a473ac02b19f54cb1a9299649c801f`. The four task families are washer_on_b30, washer_on_b24, pocket_n30 and washer_then_m30. The M24 washer-on-bolt family has validation parents only because it is a held-out combination.

The batch checks every regenerated physical object pose against its certified source within 1e-7 and writes source and regenerated RGB SHA256 for all frames. Any changed RGB is a new rendering revision bound only to its exact labels. Source geometry, split and old files are preserved. Representative visible-case images, host counts, projection error and per-split visibility counts are produced before admission.

Local checks have passed 11 focused tests, including upright/inverted host axes and YOLO rows. Full batch and visual verification are pending. This is a new class-aware 18-point dataset and requires B to explicitly change the training configuration and decoder from the existing single-class 14-point fixture model. No model is trained by this lane.

## Validated release at 01:56 UTC

The same batch call is terminal SUCCESS after five minutes. Four shards completed in 146.536 seconds. Independently fetched manifest and lineage bytes match all four returned hashes. All 120 regenerated RGB SHA256 values match their certified source frames exactly. Exact object positions and rotations match within 1e-7. The twenty parents retain the revised split, yielding 54 train and 66 val frames.

B can mount `rc-pose-support-v1` at `/pose-data` and use `/pose-data/datasets/support-pose-v1-20261129a/data.yaml`. The same folder has train.txt, val.txt and release.json. Release SHA256 is `9090517fd723184470756d7266ab2edd1108dbc81bc2456618a41a31d8ed98b1`. Exact cloud batch-result SHA256 is `5835439b97abc4eb43c72126c782d92b7a710f08ea67f59f2278842d8ec79d20`. The batch result and readback receipts are saved under evidence/.

Visible physical anchors in train/val frames are bolt tip 17/22, under-head bearing 11/20, nut upper annulus 75/66, and washer upper annulus 54/44. These are instance observations over repeated camera/role frames. They are not independent scene counts. Every added support type occurs visibly in both splits. The M24 standing-bolt task itself remains held out. All four shard validators passed, with maximum reprojection errors below 1e-12 pixels. Data worker and coordinator inspected the permanent `evidence/b30-visible-cases.png` overlay. Exact visible sample hosts, normals, face probes and parent IDs are in `b30-visible-frame-receipt.json`.

The first inspected sample is parent `03b63eebe6675a2aeba8e525`, seed 800004, train, current wrist. It has a visible M30 bolt tip and bearing, M33 washer annulus and a nut clutter annulus. No labels refer to a predicted or intended pose; all use the exact rendered physical host.

Local checks passed 11 focused tests. `make check` completed scaffold ALL PASS, but the system Python test suite encountered five existing OpenCV imports failing on missing Homebrew libx265.215.dylib. The alternate installed Python 3.12 environment lacks NumPy. The cloud batch's geometry, row, depth/host, RGB and fresh Volume checks passed. No model-quality claim or full local-suite PASS is made.

The prebooked $1 ceiling remains conservative. One 2-CPU, 4-GiB invocation completed without a retry; generation occupied 146.5 seconds plus startup. Provider-billed cost was not separately measured. Existing source Volume was mounted read-only throughout. No pose model training, new watcher or additional production model app was launched.
