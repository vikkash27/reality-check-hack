# Fixture label audit

**FIXTURE-QA · DONE · sampled geometry gate PASS.** Vikkash owns integration. Codex performed this bounded CPU audit on input commit `2eb1a776b45b6ccfddc73ca176b082d1c587ea53`. The branch is `data/mod-fixture-label-audit`. Owned outputs are this handoff and the [audit evidence](../../../../../evaluation/modular_skills/evidence/fixture-label-audit-20261129/).

## Evidence

The [first contact sheet](../../../../../evaluation/modular_skills/evidence/fixture-label-audit-20261129/sheet-1.jpg) and [second contact sheet](../../../../../evaluation/modular_skills/evidence/fixture-label-audit-20261129/sheet-2.jpg) show full RGB with the pose box, the source crop, and a numbered overlay of the serialized YOLO values. The [per-image audit](../../../../../evaluation/modular_skills/evidence/fixture-label-audit-20261129/audit.json) records source paths and hashes, sample selection, seeds, visibility, pixel residuals and visual observations.

Ten distinct tasks were selected before loading RGB from the certified 456-shard cutoff of `labels-corrected-wave-20261129a` (68,400 images). The sample covers three office, three workshop, two industrial bay and two real cell images, four wrist, three left and three right cameras, five current and five goal frames. Six images are validation and four are training. The certificate digest is `9fbdeafd07f2a88e18de41bae24dcdf1ab910a7e922ce6f539c06f00c673c4bd`. Each shard manifest and retrieved file was hash-verified.

All ten single-class rows contain 47 numeric fields and identify class 0 as fixture. Ten visible fixture boxes recover the instance-mask extrema to floating-point precision. Of 140 anchors, 107 were marked visible, 18 occluded and 15 outside the frame. Every in-frame anchor was within 1.3 × 10⁻¹³ pixels of an independent projection from the pack's fixture_v3.json via the episode fixture pose and saved camera calibration. No geometry, normalization or index mismatches were observed. Both sheets received visual inspection.

The six virtual mouth centres represent three bores and three hex pockets. The eight other indices define the block top and the inner tray rim. The pack defines no fixed post feature. A bolt standing in a bore remains a separate object. Visibility marks optical access to each virtual point, so a seated nut can leave its pocket centre visible through its central opening.

## Verification and limitations

The checked thresholds were 0.01 px in Euclidean reprojection error and 0.01 px per bounding-box edge. Out-of-frame virtual anchors must serialize to (0,0,0). The certificate, source metadata and downloaded production PNG masks were read-only. The local audit commands were `python3 /private/tmp/fq2026/check.py` and `python3 /private/tmp/fq2026/package.py`. No dependencies or runtime code changed. Depth was not independently re-rendered. The ten RGB inspections complement the recorded camera calibration. No other images, model performance or submission were evaluated. Lane B may use this sampled label gate.
