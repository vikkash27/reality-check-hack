# Six-view FLUX transfer experiment

The frozen public comparison at `29aff5d` is the release reference. On eight matched public cases the classical policy completed four and FLUX V1 completed zero. This experiment compares direct learned policies in a separate team-authored MuJoCo workcell.

## Result

Retain the classical champion. Both learned policies completed zero of three fresh, paired transfer cases. The mixed policy moved the spheres nearer their destinations. It failed to place either sphere and made negligible progress on the peg.

| Predictor | Mean joint error (rad) | Mean absolute gripper error |
|---|---:|---:|
| Stationary | 0.00255 | 0.35332 |
| Seeded FLUX before fitting | 0.02268 | 0.51215 |
| Legacy-only adapter | 0.01932 | 0.41417 |
| Mixed adapter | 0.01944 | 0.42144 |

These command metrics cover 319 single-observation windows from 13 held-out scenes. The mixed fit improved both errors over its seeded initialization. The legacy-only adapter and stationary baseline both had lower errors than the mixed adapter. Closer imitation on this panel did not predict which policy moved a sphere in the simulator.

| Fresh validation case | Legacy peak progress | Mixed peak progress | Mixed terminal progress | Mixed placed |
|---|---:|---:|---:|---:|
| Sphere capture 60812 | <0.001 | 0.146 | 0.127 | 0/1 |
| Sphere capture 60813 | <0.001 | 0.637 | 0.000 | 0/1 |
| Peg socket 60912 | <0.001 | <0.001 | 0.000 | 0/1 |

Progress is the workcell's fractional reduction in distance to the goal. Each fresh pair had identical reset hashes and reached 1,200 steps. The mixed policy used 75 predictions per episode, totalling 11.52–11.94 seconds per episode, excluding simulator and HTTP transport time. Its wrapper clipped 531–578 individual raw values per episode. The trial journal records counts, with no attribution to an individual actuator. These three diagnostic scenes do not estimate an official hidden score.

## Model and compute evidence

The two adapters each changed 218,112 trainable values. The mixed run sampled 281 distinct windows from all 86 admitted training parents over 300 updates at 7.59 updates/s. The legacy fit sampled 173 distinct windows from five parents at 9.51 updates/s. The mixed export SHA-256 is `afa013be29e56ac693619912f4c1296788062d1f6818dc4347c81d15fa3a74cb`. The private path is `reality-check-flux3-pilot:runs/transfer-fit-aad20e430ae3/mixed/adapter.safetensors`. The legacy overlay is available under the sibling `legacy/` directory. Each downloaded overlay passed an independent digest check.

Cold reconstruction took 30.50 seconds and reproduced all 112 values of a held-out command chunk exactly. Swapping only the three goal images changed one or more predictions by up to 0.00217 rad and 0.00391 gripper opening. That probe measures numerical sensitivity. The experimental class policy passed all 10 checks in the unmodified participant self-test using the mixed export and pinned private base. Its fresh process took 38.2 seconds to load and 17.616 seconds for the first call. [Official self-test output](selftest.txt)

One RTX PRO 6000 Blackwell sandbox started 145.51 seconds after creation and ran for 482.20 seconds including the self-test. The separate Modal resource-usage endpoint returned 160.78 GPU-seconds when queried after termination. The 8.04-minute figure uses the recorded task start and finish and is the conservative comparison with the 15-minute allowance. Peak allocated PyTorch GPU memory reached 26.07 GB. The private source, code revision, run configuration, data manifests and hardware are recorded in the launch and result files. The team reference rates from the earlier paired benchmark imply about $0.69 at the requested 4 CPU cores and 64 GiB RAM for this allocation; billing was not queried. [Launch](launch.json) · [Measured results](report.json) · [Allocation](usage.json) · [Mixed export](mixed/export.json)

The per-step error and three failed robot trials do not support promotion. A follow-up experiment could address the 531–578 clipped outputs and compare contact, lift, release and placement under the same independent seeds before increasing training duration. The final-family bank and competition submission slot were unused.

## Training and evaluation

The model consumes the current wrist, left and right RGB images, the corresponding three goal images, seven measured state values and the instruction. The 160 × 288 native FLUX canvas places the three current views above the three goal views. The target contains 16 successive six-joint commanded-target increments and 16 absolute gripper openings. Each prediction uses one observation and one native Euler denoising step.

The legacy fit uses 252 windows from five training parents, including clean bolt transport, corrected grasps and nut alignment. It reserves 112 windows from two more scenes. The mixed fit adds 1,995 eligible windows from 81 accepted synthetic training parents across eight families. Its independent command validation includes 207 windows from 11 sphere-capture and peg-socket scenes. Training excludes these two families, both object shapes, all validation parents and the final-family bank. The synthetic teacher required physical contact, lift, release, completion and deterministic replay. Twenty of 112 attempted synthetic demonstrations were excluded.

Both fits start with the same pinned FLUX.3 Action base and seeded UR12e projection. Each trains rank-16 adapters on the output projection of attention in the final two shared DiT blocks, together with the existing seven-channel UR12e readout. Both use 300 AdamW updates at 0.00025, one observed window per update, with a joint-plus-gripper Huber loss evaluated on commands decoded by the native serving sampler. Every training parent contributes at least one window. Remaining draws sample a family and parent uniformly. State scaling uses only legacy training observations. Action scales use the event bounds. No validation loss selects the endpoint.

The stationary command comparator emits zero joint increments and the measured opening. Command errors average steps and windows within each parent, then weight parents equally. Dynamic rows have a maximum absolute joint command above 0.002 rad or a gripper target more than 0.10 from the initial measured opening. The balanced metric averages dynamic and stationary errors equally.

Three prospective team cases were fixed in source before the fit. Sphere-capture seeds 60812 and 60813 and peg-socket seed 60912 are outside the teacher's validation collection range. Paired robot runs receive the same six-view initial observation and up to 1,200 simulator steps. Class policy input excludes simulator state, case identity, family and success predicates. Independent CPU stationary controls placed zero objects on all three at 1,200 steps.

## Reproduction

Use the exact base inventory, source hashes, run ID and engine archive recorded in the launch evidence. The benchmark world is frozen at `15104cb0ec82910c26eb61e9952ca5dcf8f18998`. The worker reconstructs the native base from the private Modal volume `reality-check-flux3-pilot`. The trainer exports only the changed tensors. Keep the base, recipe and adapter together to reproduce inference.

```sh
python -m training.transfer_fit_data "$LEGACY_SIX_VIEW" "$LEGACY_PANEL" --per-episode 28
python -m infra.modal.transfer_fit --legacy "$LEGACY_PANEL" --novel "$EXPANDED_V1" \
  --native "$VERIFIED_V1_SOURCE" --world "$FROZEN_WORLD_PACKAGE" --out "$RESULTS" \
  --steps 300 --timeout 900
```
