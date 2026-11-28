# ML-02 grouped FLUX fit

This run fits the 21,504 weights of the UR12e output projection on a frozen FLUX.3 Action trunk. Each window contains 17 consecutive RGB observations per camera at 20 Hz and 16 future action labels. Input uses the wrist, left and right views, instruction and initial seven-channel proprioception. The image pipeline converts each view to RGB, resizes to 192 × 108 with PIL bilinear sampling, then uses the native FLUX 160 × 192 grid. Goal views are outside this model's inputs.

Real labels use the DATA-01 audited achieved-motion proxies. Simulator labels are the applied target increments and the absolute gripper command. Every simulator imitation window requires a successful, hash-matched replay. Every action in the window must come from an admitted clean or recovery segment. Failed attempts, injected actions and pre-intervention prefixes contribute zero imitation targets.

## Result

| Held-out predictor | Joint MAE (rad) | Absolute gripper MAE |
|---|---:|---:|
| Seeded FLUX head before fitting | 0.01131 | 0.36673 |
| Fitted FLUX head after cold reload | 0.01039 | 0.36693 |
| Zero joint increments and current observed gripper | 0.00364 | 0.16579 |

Averaging each parent equally, joint MAE decreased 8.1% and gripper error increased 0.00021. The stationary reference had the smallest errors. Across these held-out parents, both FLUX heads put 6.25% of raw gripper predictions outside the event range. Joint predictions stayed within the per-step increment limit. Keep the fitted head experimental pending paired closed-loop evaluation. This checkpoint is a projection overlay for the pinned base and runtime code. Submission packaging and the official actual-model self-test remain open.

The RTX PRO 6000 run completed 360 updates in a network-blocked sandbox in 213.06 seconds. Peak PyTorch GPU allocation reached 74.68 GB. Reconstructing the fitted model on a fresh native policy took 29.59 seconds. A held-out probe before and after reload matched exactly. Estimated compute cost is $0.30 using the requested four CPU cores and 64 GiB of host memory and the published per-second rates. The billing dashboard determines the actual charge. [Modal pricing](https://modal.com/pricing)

## Reproduce the comparison

Start from local code revision `70b916129cd8dcef9f1da56a7a42d074e036d803`. Use a Python environment with NumPy, Pillow, PyAV and PyArrow for preparation. The launcher needs the Modal Python client. Prepare a pinned LeRobot checkout containing the relevant video shards, its DATA-01 label audit and the accepted capture directories. Inside the repository, with these paths set, run

```sh
python -m training.playground_fit_data --real-root "$REAL" --audit "$AUDIT" --out "$WORK/real"
python -m training.playground_fit_data --sim-root "$TRAY" --out "$WORK/tray"
python -m training.playground_fit_data --sim-root "$NUT" --out "$WORK/nut"
python -m infra.modal.playground_fit --upstream "$BFL_GIT" \
  --input "$WORK/real" --input "$WORK/tray" --input "$WORK/nut" \
  --epochs 4 --timeout 550 --output-root "$WORK/runs"
```

The prepared run used 90 training windows from 14 source parents and 42 validation windows from eight disjoint parents. Train and validation both cover three real tasks, clean and corrected simulated bolt-to-tray, and flat-nut alignment. Each simulator seed and every derived variant stay within one split. Normalization uses only selected training windows. The four-epoch fit uses AdamW with a learning rate of 0.00025. Reported predictions use one Euler denoising step with a fixed seed of 42 for both heads.

## Restore the experimental checkpoint

Mount Modal volume `reality-check-flux3-pilot` at `/flux`. Use the v13 image and exact upstream source in `launch.json`, with `F3_NATTEN_BACKEND=flex-fna`, `HF_HUB_OFFLINE=1` and `TRANSFORMERS_OFFLINE=1`. Each reconstruction creates a fresh model. The `trained` argument selects the fitted projection or the original seeded projection.

```python
from training.playground_fit import load_policy

base = "/flux/models/d540a6a8034004c43eb81758d2ca6ab645882126"
checkpoint = "/flux/runs/playground-20261128T134511Z-3485b12f"
policy = load_policy(base, checkpoint, device="cuda", trained=True)
```

For inference, pass `images.wrist`, `images.left`, `images.right` as batch-first CHW uint8 tensors, `state` as a batch of six measured joint positions and measured opening, and `task` as a list of strings. Use `training.playground_fit_data.frame_array` on each PIL camera image. `predict_action_chunk` outputs 16 rows in native seven-channel command units. Use the normal event boundary for closed-loop control.
