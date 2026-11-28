# Bounded wrist reobservation before a nut grasp

ML-03 / EVAL-01 follow-up, core evaluation lane under Vikkash. The experiment lives in this folder on `eval/active-nut-reobserve`. The shared upstream was `f9b931eecc4407231d894b8780c8025e2bca1522`. The previous harness came from `9722d798516389e81685fd11c7c9963290ea2b93`. The frozen motion comparator is the public camera challenger `c11228afb56e525935cc41873a57bb8172a947c1`. The earlier release and its proposed Hugging Face snapshot remain frozen.

## Skills

- The observation controller raises a measured open gripper before lateral travel. It commands at most two high viewpoints with the existing damped IK, predicts palm clearance and bounds the move to 112 control steps. Its commands maintain the accumulated joint target across handover. It returns an open-gripper hold on lost clearance, a closed gripper, unreachable travel or unresolved evidence.
- If the spatial selector lacks a comparison nut or its tripods disagree, a unique goal-changing source can trigger another observation. The original side tracker must reacquire the same source. When a comparison nut is missing, two wrist views may instead corroborate a flat source and exactly one comparison nut, with consistent world positions and a clear near/far distance gap. The two wrist observations cannot override contradictory goal-seat evidence.
- If the existing approach is about to choose an edge push, or misses its wrist refinement, stop before the first push or grasp command. Compare the latest high wrist evidence with a separate view. Scale the already published silhouette, bore, rim and pinch geometry to the inferred M24, M30 or M36. A verified flat pose hands off to the existing grasp. A verified edge pose may take one existing reorientation push if its corridor clears the registered fixture and observed decoys. Clear, agreeing flat approach behaviour delegates directly to the original executor.

The motion overlay is confined to spatial nut-to-tray cases with an empty gripper. The public fixture controller, including its handling of a previously seated first part, remains a regression control. Real-arm collision qualification and generalisation to different sequential manipulation routes require separate evidence.

## Verification design

The new development bank is 7152101–7152104. Confirmation parents are 7152291–7152296. The separate prior misses are replay examples and do not contribute gains to either bank. Banks cover the public four rooms, camera/light and fixture jitter, flat and edge starts, changed source positions, M24/M30/M36 nuts, washer and bolt distractors, contradictory text/goal and a deliberate first-request right-camera dropout. Policy packets contain six observations, text and measured proprioception. The scorer and episode seeds stay in the evaluator. Camera-only evaluation uses a ground-truth local crop centre and mathematically posed cameras while part physics is held fixed. That probe measures posture classification given a location.

Run acceptance with exact exports, the locked organiser pack and real calibration. Compare source-only and pose-only with the combined arm to distinguish improvements. Prioritise released and at-rest placement. Any incumbent completion loss, unexpected contact during an observation move, extra wrong pick, scorer violation, clamp or safety stop prevents promotion.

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
