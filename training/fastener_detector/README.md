# ML-03 fastener detector

This separate learning experiment starts from main `f9b931e` and compares source proposals with the published adaptive policy at `c11228afb56e525935cc41873a57bb8172a947c1`. It has no dependency on Moondream or a hosted service. The neural network starts from random weights. Training uses only rendered images and simulator labels.

- 144 train and 36 development layouts in the office and workshop. Forty-eight untouched final layouts in the industrial bay and real cell use new four-part asset combinations. Half the final panel aims for the organiser's neutral materials and the remainder uses bronze or graphite finishes. Final uses new layouts, new rooms, and distinct nonneutral finishes. Each parent owns three camera views and any parked-arm occlusion sibling. The arm-probe frames use the public goal arm pose and are a separate camera stress test.
- Labels come from rendered instance masks and measured pose after settling. Metric size means shaft diameter for bolts, width across flats for nuts, and outer diameter for washers. Pose uses axis elevation and an undirected yaw where the axis is sufficiently horizontal. A separate height head supports projection. Only RGB and camera identity go to the detector.
- The primary comparison uses the right tripod and raw adaptive inventory, the interface consumed by spatial grounding. Use identical visible-instance denominators, family-correct one-to-one matches, and report false proposals per frame. Count target visibility in all cameras as separate evidence. Report pose and dimensional errors for matched instances, including per-family results and native-grey versus held-out finishes. Class-aware target recall must improve by at least five percentage points overall, without a neutral-panel decline and while adding at most 0.20 false proposals per frame. If this gate passes, test the same executor on fresh paired terminal scenes it supports. The placement screen must report wrong-object moves and protective stops in addition to terminal completion.
- The network and training labels are experimental. No release files or calibration weights are changed. The dashboard's live 60-second cumulative act budget governs any future release qualification.

## Reproduction

Set `PACK` to the imported engine and `OUT` to a new private dataset directory. Use the pinned engine, MuJoCo 4.0.1 and Python 3.12.

```sh
for split in train dev final; do
  PYTHONPATH="$PACK/engine" RC_RENDER_OFFSAMPLES=0 \
    python -m training.fastener_detector.capture "$PACK" "$OUT" "$split"
done
python -m training.fastener_detector.modal_run "$OUT" local-fit
python -m training.fastener_detector.modal_run "$OUT" local-final --eval-run <fit-run-id>
```

The training worker receives the train and development archive only. The final worker loads the fitted checkpoint in a separate network-blocked sandbox with RGB inputs and no masks or pose labels. Simulator truth is stored in a separate JSON file and mask directory. These files are perceptual labels, with no successful motion demonstrations.

The final scorer uses the organiser SDK and a local export of the adaptive policy. Set `ADAPTIVE` to the export and `CALIBRATION` to the exact adaptive calibration snapshot. The terminal screen runs only after the prediction gate passes.

```sh
PYTHONPATH="$ADAPTIVE:$PACK/starter/rc_sdk" \
  python -m training.fastener_detector.score "$OUT/final" local-final/predictions.json score.json
PYTHONPATH="$PACK/engine:$PACK/starter/rc_sdk" RC_RENDER_OFFSAMPLES=0 RC_SAFETY_STOP=enforce \
  python -m training.fastener_detector.terminal "$PACK" "$ADAPTIVE" "$CALIBRATION" \
  local-fit/fastener_detector.safetensors terminal.json
```

The terminal overlay offers learned right-view nut proposals only for the explicit nearer/farther tray route, at step zero and only when the frozen inventory has fewer than two eligible nuts. It retains the same registration, source-to-goal change checks, destination selection, wrist refinement, action and safety handling. The terminal screen uses eight fresh twin-nut layouts with paired near/far requests and two separate public controls.

## Separate confirmation of the detector filter

The first holdout exposed extra false proposals. A post-filter was selected with confidence and mask-area cutoffs per family. It used only the 36 development home right-camera frames, maximised matched target proposals under a per-family false-proposal budget, and left the neural weights untouched. The resulting rules are recorded in `evidence/dev-filter.json`. Confirm uses 48 new seeds and six different four-part combinations. The initial final set is retained as the untouched result for the original detector. The same terminal admission criteria apply to confirmation.

```sh
PYTHONPATH="$PACK/engine" RC_RENDER_OFFSAMPLES=0 \
  python -m training.fastener_detector.capture "$PACK" "$OUT" confirm
python -m training.fastener_detector.calibrate "$OUT/dev" local-fit/fastener_detector.safetensors local-filter.json
python -m training.fastener_detector.predict "$OUT/confirm" local-fit/fastener_detector.safetensors local-confirm \
  --device cpu --partition confirm
PYTHONPATH="$ADAPTIVE:$PACK/starter/rc_sdk" \
  python -m training.fastener_detector.score "$OUT/confirm" local-confirm/predictions.json confirm-score.json \
  --partition confirm --filter local-filter.json
```
