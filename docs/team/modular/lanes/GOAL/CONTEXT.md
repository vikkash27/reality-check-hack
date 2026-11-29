# MOD-GOAL handoff — 01:24 GMT

Owner D, branch `learning/mod-goal-seat`. Input `76db312` fast-forwarded to `c6fae33`. Participant implementation in `evaluation/challengers/modular_scripted/goal_assignment.py`. Offline evaluator and unit tests in its sibling `test_goal_assignment.py`.

## For C

`infer_assignments(instruction, current_views, goal_views) -> list[Assignment]` accepts role-keyed dictionaries from C's `Perception.predict`. Process the six registered views together at reset. An empty return means the complete request could not be resolved safely; reobserve. Dispatch only the earliest outstanding assignment. Cache the reset goal plan because the current/goal movement test intentionally excludes already-satisfied or stationary objects.

| Field | Meaning |
| --- | --- |
| source_class, source_xyz | Part class and triangulated visible centroid in fixture metres. The grasp skill still resolves the grasp axis and contact point. |
| seat_name, target_xyz | Canonical bore/pocket and mouth centre, tray and observed goal xy at floor z, or `on:<class>` and observed ring/nut centre. These coordinates are relative to the fixture. |
| target_pose | any, standing_on_head, flat_over_bore, inserted or over_shank. |
| support_class | Supporting washer for bolt-through-washer or standing bolt for washer/nut-over-shank. Otherwise None. |
| order, confidence | Zero-based instruction order and geometric/detector agreement. Confidence is not a success probability. |

The solver uses the published static fixture dimensions. It triangulates masks from at least two geometrically independent registered views, verifies observed movement, and cross-checks relative size/proximity, seat family and requested order against the text. Nearly coincident rays, inconsistent detections, repeated same-class instances, contradictory or unresolved requests abstain. An unmodelled fixed post cannot be localized by C's 14-landmark/14-class interface. An observed standing bolt can serve as a post. The goal-image fallback handles “match the picture” and named parts “as shown”; explicit conflicting destinations veto dispatch. Generic goal-only matches that are ambiguous cannot establish operation order.

## First audit and matched impact

The first (strict all-ray) implementation achieved 145/160 complete exact plans with 15 abstentions and no incorrect accepted plans on 20 authored held-out combinations × eight paired seeds. All 15 abstentions involved a partly occluded M30 shaft in a side view. The fix excludes one camera only when its depth-normalized visible area is below 45% of the next smallest and the other two centroid rays agree within 6 mm. This is a generic occlusion check. No task names or seeds are policy inputs.

| Panel | Correct entire plans / all | Coverage | Wrong accepted |
| --- | ---: | ---: | ---: |
| Corrected 25-parent calibration pilot, M16 tray (7 held-out office) | 25/25 | 100% | 0 |
| 20 authored held-out combinations, matched harness seeds 900000–900007 | 160/160 | 100% | 0 |
| Same 20 combinations, two new confirmation seeds 900017 and 900018 | 40/40 | 100% | 0 |
| Both organiser public tasks × 4 reserved seeds | 8/8 | 100% | 0 |
| Authored washer-over-bore, ordered bolt-through-washer, M36 nut-only × 8 | 24/24 | 100% | 0 |

All rows are **label-conditioned goal assignments**, using real six-view renders with exact visible pixel masks and visible 2-D landmark labels. PnP used fixed role FOV, static landmarks and visible keypoints alone. Evaluation-only object instance IDs map mask pixel values to class labels. World poses, camera extrinsics, task IDs, seeds, episode variant and target definitions never enter the assignment function. The evaluator reads the task definition and variant only to score the returned result. Exactness covers all source classes, target seats, poses and support classes, plus ordering when required. One-sided ambiguity makes the entire plan abstain.

The correction increased matched attribution coverage by 15/160 (+9.375 percentage points). On the additional 40 confirmation cases, replacing the goal by the current views, providing only a single camera, removing all goal views, or substituting a contradictory destination each yielded 40/40 abstentions. Nut-over-post is additionally unit-tested on synthetic predictions; the pack's authored 71 does not supply an actual nut-on-post task. Confirmation seeds were examined only after the occlusion correction. Some authored combinations share physical layouts while varying instruction order, so 160 rows are not 160 independently different layouts.

**Closed-loop impact remains unmeasured.** C's current classical export omits this module, and B has no certified segmentation-plus-pose pair. Label scores establish goal attribution under measured visibility. They establish neither detector accuracy nor physical completion, precision, steps or leaderboard score. C can add goal_assignment.py and perception.py to the exported module list, connect the above plan to its generic manipulation loop, then request E's matched closed-loop replay. No new cloud GPU job, release or official submission was made by D.

## Reproduction

Baseline 5 adapter tests. Final 7 goal tests plus 5 adapter tests, all pass; both touched files pass Ruff. Run from this worktree with a Python environment containing NumPy and OpenCV:

```sh
python -m unittest evaluation.challengers.modular_scripted.test_goal_assignment evaluation.challengers.modular_scripted.test_perception
python -m evaluation.challengers.modular_scripted.test_goal_assignment --shard /private/tmp/mod-goal-panel/* /private/tmp/mod-goal-locked/* --out /private/tmp/mod-goal-final-matched.json
python -m evaluation.challengers.modular_scripted.test_goal_assignment --shard /private/tmp/mod-goal-confirmation/* --out /private/tmp/mod-goal-final-confirmation.json
python -m evaluation.challengers.modular_scripted.test_goal_assignment --shard /private/tmp/mod-goal-extra/* --out /private/tmp/mod-goal-final-extra.json
```

Use `--weights DIRECTORY` with the certified C manifest to score the same six actual RGB views through both ONNX heads. The native capture entry is `data_pipeline.modular_perception.capture.render_shard`, using organiser pack `60b22acaa2deda6b93b18d8af04e178f62a7c561`, widened eval profile and committed coverage pack (public profile for the public panel). Rendered parents are recoverable from the task IDs, seeds and profiles above. The confirmed receipts are:

| Output under /private/tmp | SHA256 |
| --- | --- |
| mod-goal-final-matched.json | dde2ec82b90c0a8f4ae1916cb338b2a2f2ec63dd1df8a665d19ea1eda1183a2c |
| mod-goal-final-confirmation.json | 7961f37ea310b099ae82fefcafa5148d6a44ccef26b82cf2e7e98175aa38d8c4 |
| mod-goal-final-extra.json | ea7d03ad2ecb0763a2dee01867eccdbcae99a03cbf319df3e50c7f2b9df8b7eb |
| mod-goal-final-pilot.json | d6a6a6da691e06889103ad746e96168696821195b38b0001a9ff70228a71e673 |
