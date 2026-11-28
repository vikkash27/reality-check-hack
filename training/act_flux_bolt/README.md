# DEX-12 bolt pickup with ACT and the FLUX.3 Action visual encoder

The participant encodes the current wrist, left and right images with the frozen pretrained KinoVAE. It sends every spatial patch to LeRobot ACT. The learned 1×1 projection sees 96 native features and three camera indicators at each position. The ACT transformer retains its spatial position encoding, state input, CVAE and action decoder. The policy predicts eight rows and sends four. On evidence of an obstructed grip and lift, the pinned public-camera guard hands control to the same geometric transport policy as the plain ACT benchmark.

[Preregistered comparison](PROTOCOL.md) · [Participant API and assets](participant-contract.json)

## Reproduction

The launcher stages code from four Git revisions. Fetch the shared ACT, evaluation and FLUX perception branches so Git can resolve them. Supply the upstream FLUX Action source directory (containing `flux_action/`) and the evaluation owner's plain ACT bundle (containing `weights/geometry/`). The launcher verifies the native source and calibration hashes. The image supplies LeRobot, NATTEN and CUDA. The private volume supplies the data and model weights.

```sh
python -m training.act_flux_bolt.launch cache "$receipts/cache" --native-source "$flux_src" --bundle "$plain_bundle"
python -m training.act_flux_bolt.launch fit "$receipts/fit" --native-source "$flux_src" --bundle "$plain_bundle"
```

Set a fresh run directory in `spec.py` before repeating the experiment. Both learning stages block networking. The fit checks the raw release, parent cache hashes, all per-window states/actions/frames against the reference and train-only statistics. The offline package test extracts the participant code, runs the image's isolated loader check, then exercises the organiser self-test on the actual checkpoint.

The separate `serve` stage supplies stateless pickup inference to the Mac simulator. It authenticates requests, accepts the three current images and measured proprioception, and returns four actions, the selected model hash, inference time and queue time. The Mac runs the calibrated guard and applies the commands. Use the normal arm for the reserved panel and the preregistered normal, all-zero and training-mean variants for the public diagnostic scenes. No simulator state enters the ACT model.

## Private artifacts

All paths below are relative to Modal volume `reality-check-flux3-pilot`.

- `datasets/act-bolt-v1/328b1e53fc911c77afd38cdc4b3d067e8ea899b7f8ef49f7e287db4f2b49d4f3` contains the hash-addressed original release.
- `runs/act-flux-bolt/encoder-swap01/cache/complete.json` indexes train/dev feature files. Each parent NPZ contains float16 `images[N,3,96,5,6]`, decision frames, measured state, eight-row commands and evaluator IDs.
- `runs/act-flux-bolt/encoder-swap01/fit/selection.json` identifies the development-selected step and action changes under visual controls.
- The selected step directory contains both ACT and KinoVAE weights, calibration, export metadata and runtime checks. The sibling `participant.zip` contains the deployable source.
