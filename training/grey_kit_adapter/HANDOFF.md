# DEX-12 grey-kit approach adaptation

The input revision is b53b91f, the frozen protocol is b5ea617, and the fit, policy and launcher are ee28389. The learning owner owns training/grey_kit_adapter. DEX-10 at 5d32a87 used a phase-supervised metric to choose saved action chunks. An earlier 218,112-parameter adapter on spheres and pegs placed 0/8 on its fresh paired layouts. These are context for this experiment and use different data and controls.

## Decision

**DEX-12 is complete. Keep the classical incumbent.** Increasing training from 2 to 31 independent parents reduced held-out early-action MAE by 43.8% and improved 11 of 12 validation parents. All 44 validation windows exceeded the declared moving threshold. The additional parents brought two more task families into training. These data support improved action imitation across these layouts. They do not establish a 10× data-to-placement scaling law.

| Training parents | Training windows | FLUX MAE, rad | FLUX direction cosine | State/time MAE, rad | Shuffled-goal FLUX MAE, rad |
|---|---|---|---|---|---|
| 2 | 8 | 0.01214 | 0.252 | 0.01150 | 0.01166 |
| 10 | 35 | 0.00790 | 0.668 | 0.00358 | 0.00797 |
| 31 | 112 | 0.00682 | 0.693 | 0.00365 | 0.00782 |

The zero-increment baseline was 0.01185 rad. With 31 parents, swapping only the goal triplet changed the output by 0.00657 rad on average and reduced direction cosine to 0.571. The state/time head still predicted the supervised increments more accurately. Raw gradient norms, changes to each trainable tensor, fit losses and per-parent errors are in the [fit report](evidence/report.json).

| Held-out layout | Classical score | FLUX-2 score | FLUX-31 score | Placement |
|---|---|---|---|---|
| M30 bolt, industrial bay, 861408 | 102.61 | 100.35 | 100.78 | All completed |
| M16 bolt and M30 nut, office fixture, 861500 | 75.67 | 75.56 | 75.39 | All completed both placements |
| M33 washer, real cell room, 861403 | 3.88 | 3.82 | 3.88 | All missed placement by 1,200 steps |
| **Mean over 3 paired layouts** | **60.72** | **59.91** | **60.02** | **2/3 each** |

The two learned arms completed the additional *seen* bolt parent 861400 in 190 steps. On the held-out bolt and fixture, the large head delayed the first close from 60 to 84 steps and from 114 to 144. It called FLUX four times per held-out layout. All three primary policies had identical reset and initial observation hashes within each layout. No trial triggered a protective stop; the engine's force mode was measure. The learned head missed the declared physical score and state-only error gates. The Mac and RTX classical washer outcomes differed. Comparisons use matched runs inside each platform. See [episodes](evidence/episodes.json) and [screening decision](evidence/summary.json).

## Artifact and verification

One network-isolated RTX PRO 6000 sandbox ran on the current-pack v13 amd64 base. The official self-test loaded the actual snapshot in 35.4 s and produced a valid six-row action in 17.183 s on its cold first call. It finished with **10 passed, 0 skipped, ALL PASS**. With the trunk warmed, the longest cumulative in-process policy time on the three FLUX-31 cases was 1.23 s, excluding HTTP transport and simulator stepping. Peak allocated CUDA memory was 25.93 GB. The native base load took 42.53 s in the fit process, and feature extraction took 47.08 s including validation goal swaps. See [self-test log](evidence/stdout.log) and [launch pins](evidence/launch.json).

The sandbox waited 1,426.01 s for allocation, then occupied one GPU for 197.89 s including fitting, physics and verification. Modal metered 196.00 GPU seconds, 784.00 CPU-core seconds and 12,543.99 GiB-seconds of memory. Applying the existing workspace rate snapshot yields approximately $0.28. Billing was not independently verified. See [resource meter](evidence/usage.json).

The private head is on Modal volume `reality-check-flux3-pilot` at `runs/grey-kit-dex12-3bebc9972f9c/snapshot/heading.safetensors`, SHA-256 `8aa7e4e2a93d521e588fb8ead257ba01bcfc3eb48c5053d342e7362639060e92`. The snapshot directory also contains the calibration and recipe. For offline loading, mount the pinned base `models/d540a6a8034004c43eb81758d2ca6ab645882126` under the snapshot root using its revision as its directory name, as in the fit runner. Only lightweight evidence and source were pushed. No official submission or public weights were produced.

Local verification used `make check` with the existing engine Python and matching cv413 path. It passed 271 tests with 10 skipped. The host default Python had a pre-existing broken Homebrew OpenCV linkage. Ruff, compileall and the parent-split audit passed. Full HTTP practice scoring, hidden tasks and physical hardware remain unmeasured.

## Model and labels

The model consumes the current and goal wrist, left and right views, instruction and seven proprioception values. The readout pools 16 native denoiser action tokens, immediately before `dit.final_layer.action_prediction_ur12e.linear`, to 128 features. A rank-16 tanh head takes those features, state and elapsed step and predicts six continuous joint increments. Only `Heading.down.weight` (16 × 136), `Heading.down.bias` (16), `Heading.up.weight` (6 × 16) and `Heading.up.bias` (6) receive gradients. All 2,294 values are optimized using AdamW on CPU against cached GPU-extracted native features. All native FLUX weights are frozen. The state/time ablation has 246 trainable values. The decoder directly generates a heading. There is no demonstration bank or discrete action selector.

The target is the average of the next six *applied* commanded-target increments. The output replaces at most six rows at an eligible decision before step 24. The script retains its gripper command for every row, tracks the changed commanded target and takes over the arm after the early approach. Grasp timing, release and placement come from the script. The physical worker sends only schema-v3 participant observations to FLUX and logs simulator state separately for evaluation.

## Reproduce

Recompute the screening decision from the committed evidence on CPU with `python3 -m training.grey_kit_adapter.summarize training/grey_kit_adapter/evidence`.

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
