# Why the original washer replay fails

The learned motor begins to diverge in its first chunk and descends while its palm is still far from the washer. The exact source replay reproduced every recorded palm and part position through the stop. The same reset succeeds when the evaluator applies the original teacher's recorded actions. The image contains a measurable washer and destination. The learned motor uses image information, but its feedback does not recover the grasp alignment.

## Physical comparison

Known development seed `7792101`, workshop, was replayed on participant pack `b19c5a62c68c830ffa174b880e1d592a42abd9bc`. All three arms started at physics hash `cc50d594f69a8692218b60e12c5896e707a5c66c93973b88fa51dbfd7ae5dc83`. The learned checkpoint is PurePolicy `1519d5a92b101a725117af68a741c61136ba52d6fbba5e2a56cf70740f204afb`, with 1,279 inputs and 222,972 randomly initialized and subsequently fitted parameters. It is the model in the original washer GIF and `.local/release-2310/reproduced-v1`. The separate 1,107-input FeedbackPolicy original-300 is outside this measurement.

- The original learned motor stopped at step 66 after 170.6 N. It made no washer contact, lifted less than 0.001 mm and scored zero. Its left gripper pad contacted the table in the archived geometry audit.
- Removing only its extra ±0.018 rad inference clip, while preserving the learned weights and ordinary ±0.05 rad output bound, made target contact at step 65. It lifted 1.41 mm, stopped at step 75 after 177.8 N and scored zero. This cap intervention provides a causal measurement of one output boundary.
- The recorded correct teacher actions made contact at step 74, lifted 193.29 mm and achieved released, settled placement at step 306 for 94.7143 points. There was no protective stop.

The native opt-in force, momentum and power stop remained enabled throughout. The original learned replay reproduced all 66 archived palm and part positions with exactly zero maximum difference. Teacher actions were replayed from an existing successful trace. This audit introduces no scripted policy or new motor controller.

At the end of the first four applied steps, learned and teacher palms were already 17.16 mm apart. Separation reached 55.93 mm at step 16 and 87.57 mm at step 32. By step 48 the teacher's palm was 0.05 mm from the washer centre in XY, while the learned palm was 65.14 mm away. At step 60 those errors were 0.60 and 84.66 mm. At the learned stop they were 0.19 and 87.82 mm. These are equal-control-step comparisons of increasingly different physical states. The report also predicts the next learned chunk from actual teacher observations to distinguish immediate prediction error from later distribution drift.

## What survives image reduction

Inference and training share the transformation `640×360 → 192×108 → 40×24 → 10×6` for each of the three current and three goal views. The final operation averages each 4×4 block. Current RGB and goal-minus-current RGB enter the MLP. Each final spatial cell spans approximately 64×60 native pixels.

At reset, evaluator segmentation finds 573 visible washer pixels in the wrist image, with a 32×32 pixel bounding box. Its occupied area becomes 2.39 equivalent pixels at 40×24 and 0.149 equivalent cells at 10×6. The most affected final cell contains only 11.18% washer pixels. The left view contains 181 visible washer pixels, with a 29×8 box. Its final contribution is 0.047 equivalent cells and 4.71% of the most affected cell. The right view contains 509 visible pixels, becoming 0.133 cells and 10.80% of the most affected cell. The goal washer similarly occupies less than 0.15 equivalent cells in every view.

The target therefore contributes a small average-colour perturbation inside broad spatial cells. The native ring boundaries and hole are not retained as distinct spatial features at this resolution. This quantifies the representation bottleneck. It does not prove that every coarse representation must fail. As the learned arm approaches, the washer grows in its wrist image. At step 60 it occupies 7,169 visible pixels and 1.87 equivalent cells, yet the controller has still failed to centre before contact.

The figure marks true visible washer pixels in red. Each inset shows the exact 10×6 RGB representation enlarged with nearest-neighbour interpolation. The first scene is the shared reset, followed by the original learned motor and correct teacher at step 48. Within each panel current cameras are above goal cameras, ordered wrist, left and right.

![True target pixels and pooled representations](target-pixels-and-trajectories.png)

## Registration and target position

Evaluator-only calls to the existing frozen camera detectors locate the source from the reset wrist image with 0.343 mm error and from step 16 with 0.220 mm error on the learned trajectory. The coarse nominal right-camera prior is 20.82 mm from the actual source. The goal-camera fixture registration locates the tray centre with 1.087 mm error. This shows why a reset-specific refinement matters and establishes that useful source and destination information is present in these six images.

These detectors generate diagnostics only. Their positions and the simulator labels never enter a learned motor command. The later wrist detector returns no estimate on either trajectory at several close viewpoints. The successful recorded teacher already refined its target while the earlier view was available. The learned representation receives no such measured target or registration result.

## Action units, clipping and fit

The six teacher labels equal successive commanded-joint-target differences exactly, with maximum error zero over the complete 306-step development teacher trace. Values are radians. Gripper labels are absolute openings in `[0,1]`. The engine applies increments to its target, and the tested model returns increments. The audited convention is consistent.

The training objective fits `tanh(logit) × 0.05`, then inference adds a smaller ±0.018 rad cap that the objective does not model. Across 99 original washer training parents and 3,555 windows, 8.96% of teacher joint labels exceed that inference cap. There are 14,220 examined four-row labels. Mean absolute joint error is 0.00204 rad before the cap and 0.00232 rad after it. In the approach phase, the cap increases error from 0.00211 to 0.00337 rad, a 59% increase. On the first 66 development steps, 24.75% of learned joint values hit the cap, while 18.18% of the matched teacher values exceed it. The teacher's first chunk requires up to 0.028 rad per step.

The cap intervention improves contact timing enough to touch the source, but it still fails and increases the observed peak force. Changing the output clip alone therefore remains an unsuccessful diagnostic. Immediate learned error also remains on teacher observations. At step zero, next-chunk joint MAE is 0.00381 rad before clipping and 0.00464 after. At teacher step 28 it is 0.00643 rad with either output boundary. Averaging a small per-row error across many quiet windows masks substantial accumulated trajectory error.

The washer training sample includes 1,383 release windows, 38.9% of this subset, and 514 approach windows, 14.5%. Close-phase gripper MAE is 0.178 and descent-phase gripper MAE is 0.138 on these fitted training examples. These are fit diagnostics, measured on training parents. They support inspecting phase and gripper errors individually instead of using one aggregate loss as a performance gate.

## Image interventions

The learned commands respond to both current and goal images. Eight pairs of distinct real washer training scenes exchange only the current, only the goal, or both image triplets while holding the receiver's state and literal instruction fixed. Median maximum joint-chunk change is 0.01064 rad for current-only swaps, 0.01001 rad for goal-only swaps and 0.00195 rad when both triplets move together. All eight current-only and all eight goal-only pairs change the commands. These interventions include whole-scene camera, room and target differences. They establish dependence on each input half and do not establish correct object grounding.

A second intervention exchanges actual teacher and learned current frames at the same development step, keeping the learned receiver's measured state, goals and instruction fixed. The maximum dispatched joint change is 0.00807 rad at step 16 and 0.01484 rad at step 32. At step 60 the gripper prediction changes by 0.1684. The unchanged goal frames produce exactly zero change, as expected. All reset images agree across arms and produce exactly zero change. This rules out an explanation based on a disconnected image input while showing that the available feedback is insufficient for reliable control in this case.

## Next learning experiment

First make the training and serving action bounds agree. Preserve the legal six-increment and absolute-gripper convention, and evaluate losses on the exact rows that inference dispatches. Revalidate this known failure before opening a new paired development bank. The cap-only failure already shows that correcting this mismatch needs another learned-control improvement.

Prioritise a spatial visual representation that retains the ring and nearby grasp geometry, with matching current and goal features. A native-resolution crop or a spatial encoder can supply this without a scripted execution fallback. Use an auxiliary source-centre or grasp-alignment target during training if the learning workstream chooses, with truth confined to supervision and evaluation. Include learner-visited misaligned approaches and recovery commands instead of only repeating successful teacher states. Report approach alignment, close/gripper error and source contact separately. Any progression to descent should be justified by the trained model's observed alignment and tested on fresh matched layouts.

Retain the frozen geometric champion for release decisions. Neither the original learned model nor this cap intervention qualifies. This diagnostic contains one previously examined physical layout and eight training-image pairs. It supplies a concrete failure mechanism and next experiment, with no held-out success claim.

## Reproduction and handoff

Task `EVAL-WASH`, input `584f39fa`, core evaluation under Vikkash. Owned source and durable results are confined to `evaluation/evidence/washer-iteration/diagnosis/`. Complete native replay artifacts are in `.local/washer-iteration/diagnosis/`, including three per-step JSON traces, target pixel montages, training errors and image-swap results. The compact [receipt](receipt.json) records all hashes, measured values, input paths and teacher-forced next-chunk errors. Local files are diagnostic artifacts and should stay outside Git.

```sh
bash evaluation/evidence/washer-iteration/diagnosis/run.sh
PYTHONDONTWRITEBYTECODE=1 /Users/vikkash/Downloads/reality-check-practice/engine/.venv/bin/python evaluation/evidence/washer-iteration/diagnosis/summarize.py
```

The existing engine Python, supplied OpenCV directory, source export, numeric calibration and the action-corrections worker's immutable data bundle are required. Native camera rendering needs a working macOS graphics connection. `run.sh` selects these existing inputs explicitly. No packages, model weights, training data or external services were changed. The scripts ran successfully, the shell wrapper passed `bash -n`, the original failure and correct teacher result reproduced, and the receipt confirms exact archived trajectory positions. This evidence supports the learning experiment above and leaves runtime release qualification to its separate checks.
