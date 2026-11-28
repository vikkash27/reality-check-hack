# ML-03 fastener detector

This separate learning experiment starts from main `f9b931e` and compares source proposals with the published adaptive policy at `c11228afb56e525935cc41873a57bb8172a947c1`. It has no dependency on Moondream or a hosted service. The neural network starts from random weights. Training uses only rendered images and simulator labels.

- 144 train and 36 development layouts in the office and workshop. Forty-eight untouched final layouts in the industrial bay and real cell use new four-part asset combinations. Half the final panel aims for the organiser's neutral materials and the remainder uses bronze or graphite finishes. Final has no training layouts, rooms or finish overrides. Each parent owns three camera views and any parked-arm occlusion sibling. The arm-probe frames use the public goal arm pose and are a separate camera stress test.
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

The training worker receives the train and development archive only. The final worker loads the fitted checkpoint in a separate network-blocked sandbox. Simulator truth is stored in a separate JSON file and mask directory. These files are perceptual labels, with no successful motion demonstrations.
