# V2 perception data

V1 remains the exact 497-shard corrected run and its first valid 10k snapshot. Finish and audit that wave before launching extra rendering. No new model training or paid image generation belongs to this lane.

Mine completed V1 records for measured visual difficulty: tiny task-part masks, fixture/part occlusion, partial off-frame fixtures, wrist-camera clipping, nearby distractors and reflective/shaded parts. Report counts by class, task, room and split. These are visual difficulty proxies until D provides actual held-out model errors. Protective stops and unsupported expert starts from C are manipulation failures, so they do not establish perception failures.

A first bounded addition may render 25 new seeds for each of 24 training task combinations selected from the largest measured visual-error groups. Keep the existing widened eval profile and six current/goal images per parent. Use a new `labels-corrected-v2-*` output root, seed base 7000000, separate immutable allowlist and distinct budget reservation. Additional seeds sample the targeted task groups; measured label statistics must confirm how many difficult examples were actually obtained. Office stays val, held-out task combinations stay val, and no existing parent changes split. Do not use evaluation-only seeds or overwrite the first snapshot.

Teammates may supply Cosmos Transfer or FLUX appearance restyles. Require generator/model revision, producer, immutable RGB/source/shard hashes, exact parent/camera/role and training split, and an independent geometry reviewer. Preserve masks and landmarks only after the reviewed restyled image passes exact instance-mask and <=2px landmark checks using `restyles.validate_restyle`. Geometry evidence is supplied by the reviewer; pixel comparisons alone do not establish that generated RGB retained geometry. Reject off-frame size changes, object movement, altered holes/edges, parent/split mismatches, or missing review. Hold-out RGB remains untouched. No teammate restyles have been supplied to A yet.

No FLUX Action job is authorised. Do not invoke generation APIs or silently treat a restyle as a new independent parent.
