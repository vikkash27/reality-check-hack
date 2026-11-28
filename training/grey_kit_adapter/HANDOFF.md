# DEX-12 grey-kit approach adaptation

The input revision is b53b91f, the frozen protocol is b5ea617, and the fit, policy and launcher are ee28389. The learning owner owns training/grey_kit_adapter. DEX-10 at 5d32a87 used a phase-supervised metric to choose saved action chunks. An earlier 218,112-parameter adapter on spheres and pegs placed 0/8 on its fresh paired layouts. These are context for this experiment and use different data and controls.

## Model and labels

The model consumes the current and goal wrist, left and right views, instruction and seven proprioception values. The readout pools 16 native denoiser action tokens, immediately before `dit.final_layer.action_prediction_ur12e.linear`, to 128 features. A rank-16 tanh head takes those features, state and elapsed step and predicts six continuous joint increments. Only `Heading.down.weight` (16 × 136), `Heading.down.bias` (16), `Heading.up.weight` (6 × 16) and `Heading.up.bias` (6) receive gradients. All 2,294 values are optimized using AdamW on CPU against cached GPU-extracted native features. All native FLUX weights are frozen. The state/time ablation has 246 trainable values. The decoder directly generates a heading. There is no demonstration bank or discrete action selector.

The target is the average of the next six *applied* commanded-target increments. The output replaces at most six rows at an eligible decision before step 24. The script retains its gripper command for every row, tracks the changed commanded target and takes over the arm after the early approach. Grasp timing, release and placement come from the script. The physical worker sends only schema-v3 participant observations to FLUX and logs simulator state separately for evaluation.

## Reproduce

Use a new panel and output directory for a new experiment. The launch command allocates one paid sandbox. It is included for reproduction. The completed experiment's immutable private artifacts and evidence are recorded below.

```sh
PILOT=/Users/vikkash/.t3/projects/reality-check-hack/.local/flux-lead-data/pilot100
PACK=/tmp/rc-pack-run88-4gbg4w7g/reality-check-practice
CACHE=/tmp/rc-modal-flux-scale
python3 -m training.grey_kit_adapter.prepare "$PILOT" /tmp/rc-dex12-panel
/Users/vikkash/.local/pipx/venvs/modal/bin/python -m training.grey_kit_adapter.launch \
  --pilot "$PILOT" --pack "$PACK" --cache "$CACHE" --panel /tmp/rc-dex12-panel \
  --output /tmp/rc-dex12-runs
python3 -m training.grey_kit_adapter.summarize /tmp/rc-dex12-runs/grey-kit-dex12-3bebc9972f9c
```

The published pilot100 v2 manifest ends in `a197`. The adapter uses its 31 positive training parents and 12 positive validation parents. The older v1 shard has a different teacher and was outside the frozen protocol. Of 3,549 replay-verified v2 windows, 156 clean decisions before step 24 enter the experiment. The nested fits use 8, 35 and 112 windows. All three use the same remaining 44 validation windows. The sets of 2, 10 and 31 training parents span 2, 4 and 4 task families respectively. More training parents therefore changes both coverage and sample count. Each parent has equal weight in the training loss and evaluation averages.

The physical panel includes previously successful validation layouts. It tests whether an early learned approach preserves or improves placement on those positives. Goal permutations keep the instruction and current observation fixed. The corpus has one matched alternative-success pair whose instruction and goal both change. It contains no isolated successful goal-only pair. The shuffle diagnoses sensitivity and does not measure correct counterfactual target selection.

## Local physical controls

The CPU-only supplemental experiment ran while the primary GPU request was queued. Each local arm used identical current-pack resets and initial observation hashes. Classical control completed 3/3. Holding the early arm increment at zero and handing off to the same script also completed 3/3. The 31-parent state/time head completed the bolt and fixture and missed the washer (3.84), for 2/3. A brief planned delay leaves the classical controller enough time to recover on these layouts. Successful hybrid placement alone therefore cannot establish value from the early learned actions. See [local episodes](evidence/mac_cpu_controls.json). The native GPU panel is compared within its own renderer.

```sh
PYTHONPATH=.:rc_sdk:/tmp/rc-dex12-cpu-probe /tmp/rc-playground-fit-venv/bin/python \
  -m training.grey_kit_adapter.cpu_controls --pilot "$PILOT" --panel /tmp/rc-dex12-panel \
  --engine-python /Users/vikkash/Downloads/reality-check-practice/engine/.venv/bin/python \
  --cv2 /Users/vikkash/.t3/projects/reality-check-hack/.local/playground/cv413 \
  --pack "$PACK" --output /tmp/rc-dex12-local-controls
```
