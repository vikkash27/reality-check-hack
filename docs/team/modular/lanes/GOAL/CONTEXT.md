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

## Instruction fallback and completed-goal handling

The image-first reference is frozen at `033a974`. The follow-up accepts the same three positional arguments. Each assignment adds `evidence` (goal_images or instruction) and `instruction_clause`. The optional keyword `completed=()` accepts previously returned Assignment objects verified complete by C in this episode. Keep those objects with the episode, clear them on reset, and pass the live current views on each replan. A complete receipt suppresses duplicate dispatch even if the completed part is subsequently occluded. With no completion receipt, a visibly occupied requested destination can trigger reobservation. The planner alone cannot confirm that the gripper released the part.

When the requested part cannot be triangulated in the goal or gives weak conflicting evidence, the text can resolve a uniquely identified current object and an observed destination. A tray requires three consistent, visible aperture landmarks and free space around its centre. A bore or hex seat requires its actual visible 2-D landmark to agree with the live registration within 6 pixels. A post requires a visually standing, geometrically compatible bolt support. For this fallback the current part needs two independent views and confidence at least 0.60. Text-derived confidence is capped at 0.69. This bounded fallback has no pose estimate for an unobserved fixed post. An unsupported size, an ungrounded qualifier, missing required evidence, or a reliable contradictory goal triggers abstention. The caller can request another observation. A persistent strong conflict still produces no assignment.

The full size qualifier is checked in image and text paths, including M42, bolt lengths, and the noun to which each selector is attached. Live detections include all recognized part classes. Any visible recognized clutter part can be selected when explicitly requested, subject to the same identity and destination gates as every other part.

All results below use actual local renders, exact visible pixel labels and the C interface. The interventions alter the supplied view predictions. They are diagnostic assignment tests, not closed-loop execution. Every accepted plan was scored for the entire requested source/seat/pose/support and required ordering.

| Matched panel and intervention | Correct / cases | Incorrect issued | Source of evidence |
| --- | ---: | ---: | --- |
| 20 held-out combinations × 8, intact | 160/160 | 0 | 296 image-derived assignments; no fallback used |
| Same 160 cases, all goal predictions removed | 160/160 | 0 | 296 instruction-derived assignments. Frozen reference abstained on all 160. |
| Independent reserved panel, only wrist goal available | 40/40 | 0 | Frozen reference abstained on all 40. |
| Independent reserved panel, no goal predictions | 40/40 | 0 | 74 instruction-derived assignments |
| Independent reserved panel, goal replaced by current masks with confidence clipped to 0.38 | 40/40 | 0 | Frozen reference abstained on all 40. |
| Independent reserved panel, reliable contradictory goal replaced by current | 40 abstentions / 40 | 0 | No dispatch |
| Independent reserved panel, unknown M42 selector on actual instructions | 40 abstentions / 40 | 0 | No dispatch |
| Independent reserved panel, only wrist current and no goals | 40 abstentions / 40 | 0 | No dispatch |
| Two public tasks, washer over bore, bolt through washer, M36 nut-only; all goal predictions removed | 32/32 | 0 | 44 instruction-derived assignments |

Across all 136 multi-operation cases in the matched panel, after supplying the verified first assignment, removing the completed source from current detections and removing every goal prediction, 136/136 replans returned exactly the remaining step. Supplying all completed assignments returned no actions in all 136. A compatible M24 nut over an observed M24 post is also checked with synthetic predictions. The authored panel covers washer-on-bolt; existing public task definitions do not yield nut-on-post physics evidence.

Reproduce using the previous evaluator command with `--damage missing_goal`, `one_goal_view`, `weak_contradiction`, `strong_contradiction`, `unknown_size` or `missing_current`. The per-case files are `/private/tmp/mod-goal-fb-final-*.json`. The matched missing-goal receipt SHA256 is `58f1b22c5451565c22fd21f31757216eb062997b3a2b5385652a314e70dafc0b`; the intact receipt is `f090aa63c8aecfce036940ab76239dbbe2886769a7adc527e352c133add409ee`. Sixteen focused tests pass including the original adapter tests; Ruff passes. No GPU or official submission was used.
