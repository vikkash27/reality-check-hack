# Bounded wrist reobservation before a nut grasp

ML-03 / EVAL-01 follow-up, core evaluation lane under Vikkash. The experiment lives in this folder on `eval/active-nut-reobserve`. The shared upstream was `f9b931eecc4407231d894b8780c8025e2bca1522`. The previous harness came from `9722d798516389e81685fd11c7c9963290ea2b93`. The frozen motion comparator is the public camera challenger `c11228afb56e525935cc41873a57bb8172a947c1`. The earlier release and its proposed Hugging Face snapshot remain frozen.

**Retain `c11228af`.** On the untouched 12 valid requests, the frozen arm settled six placements, source-only settled six, and both pose-only and combined settled four. Neither new skill gained a confirmation placement. The pose verifier abstained on two edge nuts that the frozen controller reoriented and placed. Both previously observed misses still failed in separate replays. The development bank did contain one useful M24 recovery. [Combined comparison](evidence/summary-combined.json) · [Source ablation](evidence/summary-source-only.json) · [Pose ablation](evidence/summary-pose-only.json)

## Skills

- The observation controller raises a measured open gripper before lateral travel. It commands at most two high viewpoints with the existing damped IK, predicts palm clearance and bounds the move to 112 control steps. Its commands maintain the accumulated joint target across handover. It returns an open-gripper hold on lost clearance, a closed gripper, unreachable travel or unresolved evidence.
- If the spatial selector lacks a comparison nut or its tripods disagree, a unique goal-changing source can trigger another observation. The original side tracker must reacquire the same source. When a comparison nut is missing, two wrist views may instead corroborate a flat source and exactly one comparison nut, with consistent world positions and a clear near/far distance gap. The two wrist observations cannot override contradictory goal-seat evidence.
- If the existing approach is about to choose an edge push, or misses its wrist refinement, stop before the first push or grasp command. Compare the latest high wrist evidence with a separate view. Scale the already published silhouette, bore, rim and pinch geometry to the inferred M24, M30 or M36. A verified flat pose hands off to the existing grasp. A verified edge pose may take one existing reorientation push if its corridor clears the registered fixture and observed decoys. Clear, agreeing flat approach behaviour delegates directly to the original executor.

The motion overlay is confined to spatial nut-to-tray cases with an empty gripper. The public fixture controller, including its handling of a previously seated first part, remains a regression control. Real-arm collision qualification and generalisation to different sequential manipulation routes require separate evidence.

## Verification design

The new development bank is 7152101–7152104. Confirmation parents are 7152291–7152296. The separate prior misses are replay examples and do not contribute gains to either bank. Banks cover the public four rooms, camera/light and fixture jitter, flat and edge starts, changed source positions, M24/M30/M36 nuts, washer and bolt distractors, contradictory text/goal and a deliberate first-request right-camera dropout. Policy packets contain six observations, text and measured proprioception. The scorer and episode seeds stay in the evaluator. Camera-only evaluation uses a ground-truth local crop centre and mathematically posed cameras while part physics is held fixed. That probe measures posture classification given a location.

Run acceptance with exact exports, the locked organiser pack and real calibration. Compare source-only and pose-only with the combined arm to distinguish improvements. Prioritise released and at-rest placement. Any incumbent completion loss, unexpected contact during an observation move, extra wrong pick, scorer violation, clamp or safety stop prevents promotion.

### Camera-only and terminal evidence

- The single wrist view gave eight correct and four wrong posture labels, including both edge starts called flat. Two registered views gave five correct and zero wrong, with seven abstentions, including both edge starts. The five emitted labels included M24, M30 and M36 with the correct size. [Held-out camera evidence](evidence/camera-confirmation.json)
- The combined arm started six additional observations on confirmation and none made contact. All three source scans held because the comparison body could not be verified. The three pose scans also held. The two lost edge starts were 7152292 near and 7152293 far. No arm touched a decoy, displaced a decoy by more than 10 mm, or scored a contradictory or unavailable-camera request. The public tray and two-part fixture controls both completed with byte-identical commands across all four arms. [Full combined outcomes](evidence/confirmation-combined.json)
- On development 7152104 near, the frozen arm attempted edge recovery for a flat M24 and made no contact. The pose verifier used the M24 geometry, then lifted it 156.79 mm and released it for 96.00 points at step 280. Source-only matched frozen on 5/8, and pose-only and combined settled 6/8. This layout was used in development. [Development comparison](evidence/development-summary.json) · [Recorded trial](evidence/development-recording.json)

### Protective limits

The team reported scored Run 166 at 17.03 with 6/8 public completions and one public repetition with TCP force above 150 N. The dashboard warning says this would stop the real arm. The repetition was unspecified. The local traces provide no basis for assigning the warning to a particular task or one of the step-limit runs.

All four arms repeated 18 confirmation episodes with `RC_SAFETY_STOP=enforce`. For each arm, the audited replay matched the first pass's reset, applied commands, terminal score and success. The evaluator records the organiser's 50 ms force, momentum and power means, the 5 ms flange speed and workspace/joint checks, and the phase before and after the generating action chunk. It reads simulator state after commands and supplies none of those diagnostics to the policy.

Across 72 audited confirmation episodes, the highest 50 ms TCP force was 60.116 N during nut closure, momentum was 4.061 kg·m/s during approach for the wrist view, and power was 17.755 W during the public fixture bolt lift. Peak flange speed was 0.385 m/s during the frozen tray transfer, against the separate 0.6 m/s flange stop. The smallest workspace margin was 0.121 m and the closest monitored joint limit was 20.72°. The highest issued joint increment was 0.029 rad. There were zero force, momentum or power crossings, zero protective stops, zero joint clamps and zero TCP/elbow scaling events. The 1.5 m/s command scaling threshold is separate from the flange limit and is unsuitable as a speed target. These measurements cover the tested simulator layouts and do not resolve the official force event. [Pack safety boundaries](../../../docs/competition/contestants/SAFETY.md) · [Phase-resolved peaks](evidence/summary-combined.json)

The 48 audited development episodes and four prior-miss replays also had no crossings, stops, clamps or scaling. Across all 124 episodes, the higher momentum maximum was 4.125 kg·m/s during development approach, and the higher power maximum was 20.447 W during development transfer. The 60.116 N force and 0.385 m/s flange peaks were still the overall maxima. The M24 development recovery peaked at 40.694 N during closure after a contact-free observation. [Development peaks](evidence/development-summary.json) · [Prior-miss phases](evidence/regression-summary.json)

### Reproduce

Set `PY`, `PACK`, `WEIGHTS`, `CV_PATH` if needed and a fresh `RUN` as in the [preceding experiment](../day2_camera_binding/README.md). The pose-donor revision is `5ee65e40d5bf6f3ab16800a587aed3b52e8e7fed`. Fetch the pinned motion and donor objects locally or pass the existing read-only repositories via `--base-repo` and `--donor-repo`.

```sh
git fetch origin runtime/day2-camera-binding-v1 runtime/dex16-nut-pose-scale
export RC_ENGINE_DIR="$PACK/engine" RC_WEIGHTS_DIR="$WEIGHTS"
export PYTHONPATH="$PACK/engine:$PACK/starter/rc_sdk:${CV_PATH:-}"
export RC_SAFETY_STOP=enforce RC_RENDER_OFFSAMPLES=0 PYTHONDONTWRITEBYTECODE=1
mod=evaluation.challengers.active_nut_reobserve
"$PY" -m "$mod.export" "$RUN/arms"
for arm in frozen source-only pose-only combined; do
    "$PY" -m "$mod.run" "$RUN/arms/$arm" "$RUN/confirmation/$arm" --split confirmation
done
"$PY" -m "$mod.compare" "$RUN/confirmation/frozen/report.json" "$RUN/confirmation/combined/report.json"
"$PY" -m "$mod.camera_panel" "$RUN/arms/combined" "$RUN/camera-confirmation.json" --split confirmation
make check PYTHON="$PY"
```

The executable, panel and participant tree identities were frozen at `e141677238882ec127cf709fcc5a05c3132fd490` before any confirmation episode. The later instrumentation changes only the evaluator. The exact combined export passed all ten local cold organiser checks with the real calibration. The scaffold check ran 283 tests with 17 skips and no failures. Maximum cumulative native policy time was 0.261 s for the frozen confirmation arm and 0.252 s for combined, excluding HTTP. [Freeze manifest](freeze.json) · [Local self-test](evidence/cold-local-selftest.txt)

## Handoff

Quarantine both overlays as experimental. The source-only result gives no justification for adding overhead to the release. For the next pose experiment, use balanced new edge orientations and measure both false-flat decisions and the preservation of previously successful edge grasps. Keep the M24 case as a development diagnostic. The original comparator, public fixture behaviour and submitted bundles remain the release reference. No real-arm trial or official submission was performed.
