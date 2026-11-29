# New official release verification: run 205

The authenticated portal confirms a new SCORED run 205, submitted on 29 November at 01:12 and finished at 01:17. Exact Git commit: 753637115dd28c9a50d810723d1a7d83cf37e991. Model: vikkash27/reality-check-adaptive-policy at 3aa6a607cc642162ffb4c6c0946070bb4abf1fed. Runtime: rc-policy-v13. Total: 16.85, versus run 166's 17.03. Tray: 74.71 versus 76.19; fixture: 60.08 unchanged. All hidden task scores remain zero and hidden repetitions reportedly ended normally. The source pin changed correctly; the model pin is unchanged.

All eight public success/failure flags match run 166. Seven public rows match exactly. Tray repetition 3 changed from 205 to 309 steps (+104), retained 100% precision and fell from 100.49 to 94.57 points. Tray repetitions 1/2 remain 183 steps, Q=1 and 102.13 points; repetition 4 missed at 1200 steps with zero points. Fixture rows remain 666/Q=0.958/82.92, 808/Q=0.656/77.03, missed at 1200/3.05, and 790/Q=0.664/77.33.

One aggregate TCP-force-over-150-N notice covers 1/8 public repetitions without identifying the repetition. Exact clamp breakdown, `end_reason` and `failure_code` are not disclosed in the UI. Full provenance and rows: `evaluation/challengers/modular_scripted/evidence/official-run-205-portal.json`, committed at 27f8b5b.

The new source actually ran. Git confirms its only participant change is washer.py's release/open height, 0.181 to 0.220 m above the tabletop. The affected branch is a canonical washer-to-tray request routed into `WasherTray.washer_step`. Lines 110–116 compute the tray XY and `TABLE_Z + HEIGHTS[stage]`. The `release` phase keeps the gripper closed; once near, it enters `open`, which commands opening 1 and holds for 24 steps (lines 138–141). BoltTransport and fixture insertion routes are unchanged, so the identical fixture rows are expected. Official rows do not identify the part in tray repetition 3; its identity is not claimed as observed. No submission or portal mutation was performed.

---

# C — primary scripted policy interim handoff

Task: MOD-EXPERT / PRIMARY-SCRIPTED. Human owner: Vikkash. Lane: CORE. Status: VERIFY.
Input: a5d812c247e9dd159aba339d7578d69693b02e86. Branch: data/mod-expert-recorder.
C owns `evaluation/challengers/modular_scripted/`, except D's proposed `goal_assignment.py`, plus its earlier recorder and imitation paths. Coordinator integrates. No GPU job was launched by C.

## Active priority

The primary must use trained YOLO perception, goal-image part-to-seat assignments, scripted skills, wrist visual feedback through the final 30 mm of every insertion, and bounded visual success detection/retry. The existing 6/8 classical release remains the fallback champion. C has checkpointed components and an independently runnable classical challenger; the complete learned primary is **not integrated yet**.

C is yielding its slot for the dedicated goal worker. Resume C when D's goal assignments and B's certified checkpoints are available. The public gate remains both tasks 4/4, precision at least 0.90, target below 400 applied steps. This gate has not been met.

## Runnable export and measured changes

Run `python -m evaluation.challengers.modular_scripted.export NEW_DIRECTORY` from C's worktree. It archives submitted source c11228af, overlays the participant modules, and records every file hash. Entry point: `modular_scripted.policy:ModularScriptedPolicy`. It requires the original pinned calibration under `/weights`; local override is `RC_WEIGHTS_DIR`.

- Baseline with 220 mm washer release: 6/8 public cases on reserved seeds 900000–900003, no stops or crashes. Tray successes used 296/203/194 steps at Q=1; washer seed 900003 missed. Fixture seed 900000 missed; other successes used 808/692/1031 steps at Q=0.9173/0.6317/0.4428.
- f6fd853 tested a 260 mm washer release plus a command guard: still 6/8, no stops or crashes. It did not fix washer 900003 and slowed washer 900001 from 203 to 244 steps. The 260 mm change was abandoned. Fixture 900001 improved to Q=0.9982 at 826 steps with the guard; other fixture outcomes were retained.
- cbea03b restores 220 mm release and joins locally separated bolt head/shaft contours for wrist re-acquisition. Exact formerly failed fixture seed 900000 now succeeds: 996 steps, Q=0.86105, score 76.61991, no stop. The full eight-case follow-up for this revision has not run.

Runnable measured cbea03b export: `/private/tmp/c-scripted-candidate-v2`. Source/component evidence milestone: 786e475. Compact exact rows, runtime fingerprints and artifact hashes are under `evaluation/challengers/modular_scripted/evidence/`, especially `interim-candidate-checks.json`. No 8/8, high-precision fixture gate, hidden-task gain or trained-primary performance is claimed.

## Reproduced physical failures

Washer 900003 is acquired and carried, then expelled outside the tray during closed-gripper lowering before opening. Diagnostic images and physical annotations: `/private/tmp/c-entrant-baseline-debug-v1`. Increasing release height to 260 mm did not resolve it.

Fixture 900000 originally failed `unable_to_reacquire_after_regrasp` at step 348 after successful leaning-bolt extraction and lay-down. The wrist image splits the shaft and hex head into separate grey components. The incumbent fits only the shaft as a leaning bolt, snapping its estimate back towards the fixture by about 10 cm. The new grouped local silhouette fit recovered a lying bolt at [0.5951, -0.2592], within about 2 mm of evaluator truth. The physical follow-up succeeded. No scene position is hardcoded into this fix.

Diagnostic replay and private observations: `/private/tmp/c-entrant-fixture-debug-v3`. Simulator annotations remain evaluator-only; entrant calls receive the allowed wire packet only.

## Exact learned-perception interface

`perception.Perception(weights).predict(bgr_uint8_360x640, role)` returns a ViewPrediction dictionary. Its required offline file is `weights/modular_perception.json`:

- `schema`: `modular-perception-onnx-v1`.
- `classes`: exact `perception.CLASSES`, 13 part classes followed by fixture.
- `keypoint_names`: exact `perception.KEYPOINT_NAMES`, 14 ordered landmarks.
- `fixture_anchors_m`: finite 14×3 canonical fixture-local points.
- `segment` and `pose`: each `{file, sha256}` beneath the weights root.
- Optional `confidence` and `iou`, to be selected on validation data.

The adapter expects static batch-one, FP32, 640-square RGB letterbox, raw pre-NMS ONNX outputs. It verifies artifact hashes and rejects absent or changed models. No model download or substitution occurs. It uses judging's ONNX Runtime; Ultralytics is not a runtime dependency.

ViewPrediction contains:

- `detections`: dictionaries with `class_name`, `class_id`, `confidence`, `box_xyxy` and a boolean 360×640 `mask`.
- `fixture_keypoints`: 14×3 pixel x/y/confidence, or None.
- `camera_from_fixture`: `{rotation, translation, focal, reprojection_rmse_px, inliers}`, or None.

Helpers: `register_fixture` and `pixel_to_fixture`. Registration requires at least six RANSAC inliers, reprojection RMSE at most 3 px and positive depths. `servo.fixture_to_base(view, proprio)` converts that registration using the simultaneous wrist pose.

D owns the goal-selection implementation. Proposed callable: `infer_assignments(instruction, current_views, goal_views) -> list[Assignment]`, with role-keyed ViewPrediction dictionaries. Assignment fields: source class/index or fixture-local source position, seat name, fixture-local target xyz, target pose, confidence and order. No task ID, seed or privileged state. C has not duplicated goal reasoning.

B's planned certified exports are `rc-data:/exports/perception/b-production-watch-20261129a-{segment,pose}-onnx/`, each with `model.onnx`, `model.pt` and `export.json`. Coordinator must compose the adapter manifest from certified export hashes. Runtime pilot weights are not promoted checkpoints. No actual learned ONNX checkpoint forward was performed by C yet.

## Wrist feedback, success evidence and retry

`servo.WristServo.correction(prediction, proprio, class_name, target_xy, object_height_base, distance_to_contact)` activates within the final 30 mm, caps each lateral correction at 2 mm and blocks after six consecutive missing-evidence calls.

`PlacementEvidence.update(step, prediction, proprio, class_name, target_xyz_base)` requires an open gripper and three stable fixture-relative observations. This is visual evidence, never an organiser success signal. Occluded or ambiguous parts cannot be certified.

`RetryBudget.request(step, act_seconds)` permits at most two retries, reserves 150 remaining steps and uses the conservative 60-second cumulative act budget with a five-second margin.

These components are numerically checked but are **not yet wired into an end-to-end learned controller**. Do not describe the current classical entry point as using them.

## Verification

Seventeen focused CPU tests passed: twelve recorder/validator checks and five learned-adapter checks. Adapter checks cover RGB padding, class/mask decoding, keypoint unpadding, PnP/ray roundtrip and malformed/nonfinite output rejection.

A separate check against the actual exported geometry passed for the 2 mm servo cap, 30 mm activation, missing-view deadman, three-observation released stability, duplicate-step rejection, bounded retries, episode/60-second act margins and safe command target accumulation. Evidence is recorded in `interim-candidate-checks.json`. These are component checks, not learned-model physics evidence.

## Actual official results

C read the authenticated existing Chrome portal and found exactly three team runs: 33, 88 and 166. Structured transcriptions with source URLs and evidence limits are committed as `evidence/official-run-{33,88,166}-portal.json`.

Run 166: code c11228af, model 3aa6a60, total 17.03. Tray 3/4 at Q=1; fixture 3/4 at Q=0.958/0.656/0.664. Its two misses used 1200 steps, scoring 0 and 3.05. One aggregate TCP-force-over-150-N notice covers the eight public repetitions; no per-case attribution is shown. All hidden task scores are zero and hidden repetitions reportedly ended normally. Logs contain runtime-ready messages and omitted request lines, without participant failure diagnosis.

Exact API `end_reason`, `failure_code` and clamp breakdown are not exposed by this portal UI. The documented root API URL returned HTTP 405. Missing fields are explicitly null, not invented. Run 33 has inconsistent displayed values: header 6.40 versus score body 0.52 and rows from a different apparent score generation; the discrepancy is preserved.

## Earlier recorder and real-data handoff for F/E

Simulator-truth expert: `data_pipeline.modular_coverage.expert.SimulatorTruthExpert(env, mujoco).act(step) -> (finite7, phase)`, substantive revision 9e82621. This is data-generation-only, with explicit unsupported starts/goals. D's complete paired truth harness measured 85/568 overall and 85/253 supported, versus baseline 26/568 and 26/87 supported. Oracle evidence does not establish entrant performance.

Accepted source episodes:

- `/private/tmp/c-expert-record-truth-v1/modular-13a47271f48d565ca060523a/episode.json`: new expert washer-over-bore, 358 steps, Q=1, exact rendered replay; not yet converted/reloaded.
- `/private/tmp/c-expert-record-native-v1/*/episode.json`: baseline M16 tray, 256 steps, Q=1. Actual LeRobot v3 conversion/reload passed: six current/goal views pixel-exact at frames 0/128/255, instruction exact and float32 state/action tolerance 3e-7.

Official real-data v3.0 was verified read-only at 39a058fa0a71ab0ae60dbdc14a83bab9e4964551: 59 JSON human recordings, 31 MCAP policy recordings, 22,410 frames. No within-episode J6 jumps over π occurred. Actions exactly equal next measured joint states across 22,320 pairs; conversion metadata says inferred achieved targets, not original controller commands. No +2π correction or real-data rewrite was applied, and those labels were not silently mixed with commanded-target simulator labels.

## Next ready task

Free C's slot for the goal worker. Resume C to integrate certified B exports and D assignments, connect wrist feedback and bounded retry, then run the actual paired public primary gate and authored held-out diagnostics. No deployment/submission is authorized from component checks alone; coordinator owns packaging and pinning.

## Trained generic integration — 01:22 GMT

Task MOD-CORE. Input C's clean worktree revision `7b87ba71828009f43a51ea51bd398a3771706ac5` and integrated coordination reference `e1648d03cbc4a7f2064ee17f354805fed6b4633a`. Own `evaluation/challengers/modular_scripted/` integration and packaging, excluding the separately owned generic skill module. Acceptance is focused CPU checks, strict production-weight load, official self-test with actual weights, and frozen export to E for public and authored held-out gates.

First estimate: executable orchestration and package interface by about 01:45 GMT, subject to goal and skill interfaces. Earliest trained freeze is 10–15 minutes after compatible production segment and pose ONNX files, metadata, and both sibling modules are available. B's 11s run has no measured production epoch rate at this checkpoint, and the early-production V0 run has no verified paired exports yet. No absolute trained-build ETA until the earlier pair publishes throughput and export availability. Start locally with existing component checks; C shared budget $20 with no spend started.

Executable core package staged around 01:28 GMT. Goal plan source selected at `033a974259846d6838d67d14a843faac796265e6`. Initial complete plan is retained across subsequent placements, and fresh observed source/goal geometry drives dispatch and verification. Empty plans and duplicate classes with ambiguous registration are uncertain. Goal API coordination requested from the owner: publish supported current/goal instance localization plus per-assignment pose and support verification without reparsing after each placement. A semantic fallback must supply a unique current instance, grounded seat and a verifiable relation. An absent goal detection or unknown explicit fastener size cannot silently become another class. The current implementation reuses the committed localizer, requires actual observations for all poses and supports, and captures phase, registration, motion, retry and abstention evidence through `RC_E_TRACE=1`.

## Generic controller source verified — 01:33 GMT

- Source freeze `7e21b1913d8e4676aa9972e27238158b4aee9255` includes core controller, goal fallback `3388d0b`, skills `483145d`, and measured signed-bolt correction `3b5ddba`. The source-only package uses the archived UR kinematics and unmodified official self-test/sample fixtures. It imports no public dispatch controller or simulator truth.
- Goal-photo assignments remain stable across iterations. Instruction fallbacks are explicitly labelled, rechecked to preserve the same class, seat and support, verified from released part geometry and the live support where applicable. Unknown metric sizes and ambiguous duplicate classes abstain. Sensor-view acquisition is bounded, and the arm issues no more movement after the watchdog or observed scene match. The commanded flange velocity guard is 0.35 m/s; no physical flange-speed or force-sensor claim.
- Focused `python -m unittest discover -s evaluation/challengers/modular_scripted -t . -p 'test_*.py' -q`: 28/28 PASS, including retained multipart plan, support verification, no-goal-detection fallback, holding on failed recovery and rejection of nonfinite increments. Pinned-pack `make check`: 283 tests, 17 skips, exit 0. Its organiser self-test used only the scaffold HOLD fixture. Offline organiser ARM64 image digest `sha256:44c732f59be0be553e9ed6a1b2094f01d6065a0394280f4b6038f02816a40375` successfully imported OpenCV 4.13.0, ONNX Runtime 1.32.0 and the SDK.
- Freeze command: `python -m evaluation.challengers.modular_scripted.export OUTPUT --segment SEGMENT_EXPORT --pose POSE_EXPORT --fixture-spec PINNED_PACK/engine/rc_engine/assets/fixture/fixture_v3.json --revision 7e21b1913d8e4676aa9972e27238158b4aee9255`. Use the matched V0 pair first. It creates immutable `participant/`, `weights/` and `receipt.json` with full file hashes, training receipts and per-head snapshots. Separately labelled mixed production has an explicit opt-in; smoke exports and class/keypoint/hash mismatches are rejected.
- Pending: both production ONNX descriptors/models, fresh weight load/warmup, organiser self-test with the real pair, and E's paired public/held-out rows. V0 manager and GPU smoke IDs in integrated lane V0. No C compute spend or release. Earliest freeze remains 10–15 minutes after both production artifacts are verified.
- E call IDs, volume paths and exact comparison rows are recorded in `docs/team/modular/lanes/E/CONTEXT.md` in the `mod-coverage-harness` worktree. Existing reference calls are separate from the pending trained run.

## Production quality gate verified — 01:45 GMT

- Integration-ready source `f293f8c49e97b1b2c855e64e8c30b0497c3a69b0` includes semantic fallback, signed bolt correction and strict production quality admission. From this worktree, `PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="/private/tmp/rc-skills-v2-candidate:$PWD/rc_sdk" /private/tmp/c-expert-lerobot/bin/python -m unittest discover -s evaluation/challengers/modular_scripted -t . -p 'test_*.py' -q` passed all 31 checks. The earlier pinned-pack scaffold run passed 283 tests with 17 skips.
- Freeze with the command above using `--revision f293f8c49e97b1b2c855e64e8c30b0497c3a69b0 --segment-validation SEGMENT_WRAPPER_RESULT_JSON --pose-validation POSE_WRAPPER_RESULT_JSON --validation-dataset CERTIFIED_METADATA_DIR`. That directory contains `snapshot.json`, `production_certificate.json` and both SHA256 sidecars. The raw epoch wrappers must bind the exact ONNX source checkpoints to that certified validation snapshot. Independent validation can use its raw report instead, with the non-smoke `wrapper_result.json` alongside each export descriptor. Both heads must share one authoritative validation fingerprint. The exporter and loader verify original evidence bytes and require mask mAP50 strictly above 0.70 and keypoint mAP50 strictly above 0.60. Equal scores fail. Receipt and manifest record the original hashes and both training and validation fingerprints.
- Label-observation engineering replay `/private/tmp/rc-core-label-loop-20261129.json` used 80 authored interventions, exact visible mask/keypoint predictions, native reset proprio and emulated placement receipts. Registration passed 80/80. Missing or ambiguous washer-post support deferred 16/16 dispatches. Both nut-only and two-nut sequences matched in 32/32 intact and missing-goal tests. Washer-post matched 14/16 and mixed tray/bore 9/16 in the variants that remove wrist part masks after simulated release. Remaining cases reobserved. Actual model and physical behaviour remain unmeasured.
- Lane B is consolidating training on the frozen 68,400-image certified source (36,060 train and 32,340 validation). V0 smoke artifacts are ineligible. No qualifying production pair is published yet. Source and packaging are ready. Trained freeze is estimated 10–15 minutes after two qualifying ONNX/proof pairs become available. E and the actual organiser self-test wait for that frozen source and weight tree.

## Tray verification correction

`db8b991da2dccd813eccb1799e3a66759cecba3d` accounts for visible centroid height across a thick nut behind the tray wall. Four seated M36 examples measured 29.8–34.7 mm in two registered side views, above the previous 29.5 mm cutoff and within the physical 4–35 mm envelope. Exact replay with unplaced wrist parts retained checks 80/80 registrations, 62/64 nominal matches and 16/16 safe deferrals for missing or ambiguous post support. The no-goal tray+bore panel improved from 4/8 to 8/8. Two washer-post verifications reobserved the view with the placed washer hidden. The exact test command above now passes 32/32. Receipt `/private/tmp/rc-core-label-loop-postfix-20261129.json`, SHA256 `13e5fbcc161675b0b1af897fddf3a829fddebea4048de7da35c907faba5ff864`. These are label-observation and sequencing checks with emulated release. B estimates about 45 minutes for its FAST eight-epoch pair, subject to the measured admission gates.

## Exact physics progression and optical interface

E's corrected evaluator-only physics baseline `60da1e443ba7c8f14bae070e6c0de3e8ee861541` is recorded in `/private/tmp/rc-e-oracle-baseline-base-60da1e4` and E CONTEXT. Its world-to-base conversion subtracts 0.187 m from position before applying the normal controller. Fixed panel uses the same 20 distinct authored held-out cases at seed 900000, actual organiser physics and exact observer inputs in the evaluation adapter. First sampled transport variant `a3d4c64` reached 5/20, Q 0.732608 over five successes and 656.8 steps per success; 8 transport, 4 place and 3 verify. It logged zero scorer force peaks over 120 N. The subsequent full-path module (`5dc4ef5`, hash `e6e89aa…`) reached 12/20; the separate latched nut face alignment overlay (`ef2d927…`) reached 15/20, Q 0.827200 across 15 successes and 681.27 mean successful steps. E's file records the authoritative source and evaluator fingerprints. These are exact-observation diagnostics; actual RGB-only and trained rollout gates remain separate.

Optical will be an explicit separate entrant with manifest entry point `modular_scripted.optical_policy:OpticalGenericPolicy`. The common controller calls provider `warmup()`, optional `set_observation(obs)` once before an inference group, then `predict(bgr, role, *, pose=True)`. The packet includes episode ID, step, six RGB views and current measured proprio. Goal wrist pose cannot be borrowed from current. Views use BGR uint8 360×640 and registered roles wrist/left/right. Predictions use the existing class/instance mask, 14 ordered fixture landmark and `camera_from_fixture` fields. R,t are canonical fixture metres to OpenCV camera; arm commands use UR base-link and the table is z=-0.187 m there. Ambiguity returns missing evidence. Named posts come from live support masks; the 14 fixture landmarks contain no posts. The assembler will copy and hash whichever numeric optical assets the provider gives, without imposing a new schema. Please record the exact filenames, source revisions and digests in the optical lane when available. No runtime force/wrench input is present; force values in evidence are from the scorer.

The fixed 9/20 observer baseline is reserved for E's fresh 20+8 diagnostic. The optical implementation is only eligible for comparison after actual RGB-only public and held-out physics. It has no trained proof or automatic fallback. The trained entry retains its separate strict validation gates. Core owns composition/export and retry budget, optical worker owns the provider, and D owns visible support/flatness. Source/asset packaging and runtime execution with the actual provider remain pending.

## Owner handoff — 02:21 GMT

Task MOD-CORE. Worktree `data/mod-expert-recorder`. Latest committed runtime source `c5ad9ea7154a9d4f1ffaa1c0afe9ad402599c204`, with ddcae0d optical provider, f169329 live support, pinned 7536371 motion and calibration 3aa6a60. Export `/private/tmp/rc-c-sensor-ddca-lock`, receipt SHA256 `86487863673367cd4174451a3ea9ab3f95791d93fcb5abd71a685f8ebb8c1c8c`. Seven archived actuator files verified byte-identical. Exact test command above passed 43 focused tests. The older a534 optical TRAIN smoke was 0/2 with no assignments. E's two actual public sensor-only comparisons were 3/8 (initial) and 4/8 (ddcae0d). The latter was 4/4 tray, 0/4 fixture, Q1.0 and 277 steps on the four successes, zero clamps, protective stops or runtime errors. Current promotion requires public >=6/8, zero protective stops, then sealed fresh held-out >=4/20. This source did not qualify and fresh held-out remained sealed.

The diagnostic-only exact observer/physics source at `40a145350771da3d3dfbfc56b4566348c97f80a4` retained 15/20 (Q 0.827200, 681.27 steps over 15). Skills' separate dwell commit `bb3b27fccaee4063d0600d99ad3dd324a64ce969` reached 17/20 on those same cases. E owns all physics and actual sensor panel records. Current runtime consumes no wrench or force field. Scorer force evidence and release authority remain with E and the parent. No C cloud job or official submission.

Uncommitted checkpoint `/private/tmp/rc-c-owner-handoff-20261129` includes SHA256SUMS. Its `generic_policy.py`, `goal_assignment.py` and `locked_primitives.py` are a separate, uncommitted fixture-grounding patch against c5ad9ea for the exact same archive. It supplies identifiable part and seat observations from existing stereo RGB and calibrated leaf estimators to D's generic planner when its normal plan is incomplete, while preserving all actual instruction cross-checks. The two ordinary TRAIN reset packets are under `/private/tmp/rc-optical-training-resets`. On `ours_pocket_n30-240000` the first supplement recovered a correct M30-to-hex plan, but the default archived locator reported nut unobserved. The latest staged file ties in the archive's own successful detailed shape fit and GroundedNut/GroundedBolt initializers when the default locator abstains. The V2 optical participant is inspectable at `/private/tmp/rc-c-fixture-lock-trial-v2/participant`. Its copied receipt predates the three updated files and is not a new canonical receipt. A live TRAIN run was attempted but the old coverage CLI rejected seed 240000 before starting physics. Use the approved rotating TRAIN runner which accepts this bank. No final runtime result from V2.

The uncommitted `generic_skills.py` in the same checkpoint uses Skills' preflight `e2407d0b71d38511c76bc4b0f500f22cf490e251` plus closed-grip laydown/regrasp when the vertical carry solver finds no branch. It requires two registered views covering the free tabletop footprint, a guarded reachable high/standoff/release path and one available shared retry. It then reobserves and replans the next grasp. It remains unverified and is separate from the V2 fixture-grounding trial. D's strict seating estimator `8b80dde` exists in the committed worktree, but is not wired into c5ad9ea's controller/export. The two short-baseline active wrist confirmations were planned and not implemented. Passive evidence did not establish a positive 1 mm absolute bound; uncertainty must remain explicit.

Next C action is verify the fixture-grounding supplement on ordinary rotating TRAIN-only packets with E, then audit the immutable public 2x4 with zero stops before opening any fresh held-out panel. Keep the two staged changes independently attributable. Coordinate close-wrist absolute evidence with D before claiming strict verification. Production segmentation and pose still require the existing strict >0.70/>0.60 quality and snapshot gates. All C write/eval leases relinquished at handoff.
