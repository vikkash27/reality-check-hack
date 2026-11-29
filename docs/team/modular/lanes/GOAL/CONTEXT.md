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

## Observed support axis before pose v1

Input `3388d0b`. Core already handles the last-30-mm support re-acquisition and placement verification. I traced E's actual fallback failure on authored washer-on-bolt seed 900004: the released incumbent held for 1,200 steps. The new component resolves the support for that reset from image observations. No physical success or score change has been measured for the new component.

**Runtime contract.** For an instruction requesting a nut/washer on a post, supply the current and goal role-keyed BGR images alongside C's segmentation predictions. Production proposals require bolt masks in a wrist and a side view. The observer fits the published shank length, diameter and broader head to the two actual masks, resolves the bolt class and fixture-relative base axis, and abstains on close competing hypotheses. It never treats any of the 14 existing fixture landmarks as a fixed post. If the pose head is absent, the already-shipped optical registration code fits the observed fixture contours; a current wrist different from the parked goal view requires the simultaneous allowed proprioception. Right and wrist provide independent observations. Support verification requires visible upper shank pixels in the goal and newly visible material around the head consistent with the requested washer/nut. A visible empty fixture, unreconciled support discrepancy, insufficient view coverage or low-quality fit returns no plan.

Core can call `ground_support_views(current_bgr, current_views, goal_bgr, goal_views, source_class=selected_source, proprio=obs["proprio"])` **before rejecting unavailable keypoint registration**. An unresolved result is None; reobserve. A successful result is (augmented_current_views, augmented_goal_views, StandingSupport). Retain these registered views for the controller and verification; StandingSupport exposes class_name, base_xyz in fixture metres, confidence and actual masks by role. Current registration during a moved wrist uses its live proprio. The optical registration carries method=fixture_silhouette, zero landmark inliers and the measured contour reprojection RMSE. Existing stronger PnP registrations are preserved. Alternatively `infer_assignments(..., current_images=current_bgr, goal_images=goal_bgr, proprio=obs["proprio"])` performs this check for a named support request. These are reset/reobservation operations. A seed-specific location is never supplied. The new functions live inside the already exported goal_assignment.py; no participant file-list change is needed.

### Measured support attribution

All observer inputs used the organiser's RGB JPEG encoding at quality 90, chroma subsampling 0. Six camera hashes per case matched the native audit for the six available overlapping archived cases. The following denominators report complete source/support plans:

| Input to the mask-only matcher | Washer-on-M24, 10 held-out seeds | Nut-on-M30, 8 supplemental renders | 28 unrelated goals | Wrong issued |
| --- | ---: | ---: | ---: | ---: |
| Genuine RGB observations only, classical contour/shape segmentation provider | 5 correct, 5 abstentions | 3 correct, 5 abstentions | 28 abstentions | 0 |
| Exact rendered 2-D instance masks, no pose labels | 9 correct, 1 abstention | 7 correct, 1 abstention | 28 abstentions | 0 |
| Actual trained segmentation ONNX | 0 evaluated | 0 evaluated | 0 evaluated | Unknown |

The genuine RGB observer consumed no label pixels, keypoints, object IDs, world poses, seed or task name. The frozen participant outline classifier supplies source identity; neutral image components and observed shapes supply support masks in this shadow provider. The normal runtime consumes segmentation detections. Both rows route through the same production mask matcher and full goal plan. In the label-conditioned row, only 2-D class and instance masks were replaced by exact labels; fixture and camera registration still came from measured silhouettes. Evaluation-only truth measured axis error after the decision. The fixture has zero fixed-post anchors.

On the genuine RGB path, seed 900004 returned M33 washer → observed M24 bolt with 4.22 mm axis error. Median error was 3.47 mm for five accepted washers and 3.53 mm for three accepted nuts; maxima were 4.22 and 5.97 mm. Exact masks reduced median error to 0.86 mm over nine washers and 1.58 mm over seven nuts; maxima were 1.77 and 4.16 mm. Millimetre-scale terminal servo remains necessary. One supplemental nut scene failed silhouette registration. The accepted physical tolerances and manipulation score have not been tested. No complete trained segmentation artifact was available locally for this run.

The 28 unrelated inputs comprised 10 nut-only, 10 multipart bolt/nut fixture, and 8 washer-over-bore resets. The evaluator deliberately requested the support relation on these negatives. Replacing the goal with the unchanged current images withheld all 46/46 cases in each input mode. Removing all current bolt masks or contradicting the goal support class each withheld all 46/46 in the mask mode, including all 18 original positives. Existing held-out functional regressions remained 160/160 on intact view labels and 160/160 without goal predictions. Eighteen focused unit checks and touched-file Ruff checks pass.

**Supplemental data.** The organiser task validator only supports a washer over a bolt or a bolt through a washer. For the eight nut-on-bolt image checks, the offline evaluator rendered genuine M30 nut and M30 bolt geometry with the nut placed over its shank in the reference picture, seeds 900030–900037. These are photographic diagnostics, not organiser-scored tasks or successful trajectories. The generator is `render_diagnostic_nuts(pack_dir, output_dir)` inside test_support_observer.py. Authored washer seeds were 900000–900007, 900017 and 900018. See `/private/tmp/mod-goal-support-nut-render-v2` and the earlier retained authored shards.

**Reproduction.** Use the existing frozen participant export and its organiser SDK on PYTHONPATH for optical registration. Run `python -P -m evaluation.challengers.modular_scripted.test_support_observer --mode rgb --shard <render directories> --out <receipt.json>`; `--mode labels` scores the 2-D-label upper bound. `--mode onnx --segment /weights/model.onnx` runs the real segmentation head without a keypoint model. Options for damaged inputs are bare_goal, missing_support, and contradictory_support. Files under `/private/tmp/mod-post-jpeg-*` contain each case, all six JPEG hashes, selected source/support, axis error and abstention. SHA256 for the true RGB receipt is `5d8c7c8b873f603618724b80e842373f61a60332c3f598c4d46670891b9b8d7a`; the 2-D mask receipt is `048db8139da9bef59ee35c67a866b97f42ac68963ba37d24f7cca49a9a521b8b`. No cloud job, checkpoint modification or official submission.

## Released-part orientation and absolute seating verification

Input revision f169329. The callable is `assess_seat_orientation(class_name, current_views, goal_views, target_center_xyz, *, xy_tolerance_m, height_tolerance_m, tilt_tolerance_deg, yaw_tolerance_deg=None, pose=None, reference_accuracy=None)` in seat_orientation.py. Supply C's role-keyed registered ViewPredictions, a fixture-local seated **part center** including half thickness, the class/seat XY tolerance and optional hex yaw tolerance. At least two independent observed masks must agree. The returned SeatingAssessment includes a state, reason, supporting roles and any measured bounds. The four states are seated, edge, misaligned and uncertain. The runtime uses only masks, camera matrices, public fastener dimensions, supplied target and optional bounded live evidence.

The only completion state is seated. Absolute center-height error must be at most 1 mm and the upper tilt bound must be strictly below 10°. Calling with looser tolerances still enforces these limits. A recovered outer outline, bore or plausible normal family alone cannot establish either bound. A SeatPoseEvidence provider must bound both its current relative pose and the target/registration error. A SeatReferenceAccuracy provider must bound errors for the same source, class and registration. Neither certificate is installed by default. C owns wrist reobservation and up to two re-grasp/re-placement attempts. Include seat_orientation.py in the participant export when wiring the call.

**Three archived physical regressions.** Re-ran the frozen 60da1e4 oracle diagnostic through the original 1,200 steps, then independently rendered wrist, left and right images. Seed 900000 for ours_pocket_n24, ours_n24_n30 and ours_n24_n36 reproduced ~90° tilt and 7.223 mm center-height error. On original JPEG observations with neutral-component optical masks, all three received an explicit failure (one edge, two misaligned). Exact 2-D labels gave three edge verdicts. Each row is the same three physical failures. Inference had no access to evaluator state. The RGB mask provider consumed the requested class/target, allowed proprio and observed fixture silhouettes. This is a target-conditioned optical diagnostic, without a trained class segmenter.

**New rotating authored controls.** M24 pocket and M33 washer-over-bore tasks each used four fresh fitting seeds (4060515, 4062316, 4062317, 4063670) and four development-validation seeds (4064247, 4064786, 4066389, 4067305). The 14 conditions per scene comprise the actual reset, 0/8/10/11/17/40/65° inclination, 0.6/1.4/2.5/6 mm height offsets, 8 mm XY offset and 30° yaw. The altered controls are independent camera renders of prescribed poses, not physical manipulation successes. Ground truth was read after inference. The scorer used actual tilt rather than nominal control angle; a 30° rotation around the normal is valid for a washer.

| Held development poses | Valid under all limits | Invalid | Explicitly rejected invalid | Uncertain | Verified valid / false verified |
| --- | ---: | ---: | ---: | ---: | ---: |
| RGB JPEG with optical registration and masks | 32 | 80 | 0 | 112 | 0 / 0 |
| Labeled 2-D instance masks and visible fixture landmarks | 32 | 80 | 16 | 96 | 0 / 0 |

The empirical calibration experiment used only the fitting scenes and required eight qualifying matches per class. Genuine RGB supplied insufficient examples for either class. The single matched held RGB nut had a 1.308 mm relative vertical bound before any absolute calibration allowance. On held labels, even the best relative vertical bounds were 1.024 mm (nut) and 1.028 mm (washer). Neither clears the 1 mm absolute gate. The unit case with valid synthetic measured pose bounds verifies. No real positive certificate, trained-mask trial, release evaluation or physical score is claimed.

**Reproduction.** Use the organiser SDK and the frozen participant snapshot on PYTHONPATH. Run `python -P -m evaluation.challengers.modular_scripted.test_seat_orientation --mode rgb --scene /private/tmp/mod-goal-orientation-development-v1/* --calibrate-rotating --out <receipt>`. Repeat with `--mode labels` for the labeled upper bound. For archived regression use /private/tmp/mod-goal-orientation-terminal-v2/* without the calibration option. Local capture drivers are /private/tmp/rc-goal-orient-dev-capture.py and /private/tmp/rc-goal-orient-capture-v2.py. They depend on frozen evaluator /private/tmp/rc-e-exact-physics.py, SHA256 846f0e7a809212e39ee4478d41188ddaa1db313e14c1af24485d2331f71d869c. Detailed receipts /private/tmp/mod-goal-orient-{rotating,regression}-{rgb,labels}.json have respective SHA256 prefixes 69a8358d, fac7229d, aaf92364 and 3ff356f2. All 23 seat, support, goal and perception unit checks pass. Both new modules pass Ruff.
