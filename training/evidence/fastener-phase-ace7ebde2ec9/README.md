# DEX-10 · Two-demonstration FLUX overfit

**Keep Run 88 as the release reference.** The FLUX specialist grasped, lifted and placed both training bolts from their resets. It made no robot contact with the target bolt on any of three held-out layouts. The replay teacher placed all five. The organiser self-test loaded the exported specialist and passed all ten checks. [Physical episodes](episodes.json) · [Self-test](selftest.txt) · [First divergent rollout, MP4](paired-divergence.mp4) · [Gripper and lift traces](grasp-and-lift.png)

| Current-pack controller | Training placements | Held-out placements | Held-out protective stops |
|---|---:|---:|---:|
| Replayed teacher commands | 2/2 | 3/3 | 0 |
| FLUX feature specialist | 2/2 | 0/3 | 1 |
| Proprioception and clock specialist | 1/2 | 0/3 | 0 |
| Open-gripper stationary control | 0/2 | 0/3 | 0 |
| Run 88 classical controller | 2/2 | 1/3 | 0 |

All five variants received a fresh reset with identical physics and six-image digests per layout. The diagnostic ceiling was **360 steps**, or 18 seconds of simulated time. All teachers completed within 297 steps. The physical runs called the participant class directly and applied each returned command through the current organiser parser and MuJoCo engine. Held-out scores for FLUX were zero in all three cases. These are public-task diagnostic layouts.

## What the arm did

| Seed | Split | Teacher / FLUX first close | Teacher / FLUX contact lift | FLUX outcome |
|---|---|---:|---:|---|
| 10004 | Train | 60 / 60 | 156 / 156 mm | Placed in 230 steps, 98.83 points |
| 10006 | Train | 60 / 60 | 155 / 155 mm | Placed in 187 steps, 101.82 points |
| 10038 | Validation | 78 / 12 | 157 / 0 mm | Reached 360 steps without contact |
| 861214 | Validation | 103 / 42 | 141 / 0 mm | Reached 360 steps without contact |
| 861222 | Validation | 102 / 0 | 141 / 0 mm | Left safety plane at step 228, y = 0.451 m |

Contact means the engine measured contact between the requested part and a robot geom. Lift is the greatest increase in part height during contact. Both seen placements met the engine’s released, settled goal predicate. Through the full successful trajectories, the greatest measured-joint difference from the live teacher was below 8 × 10⁻¹³ radians. On all three held-out layouts the first applied joint command differed from the teacher by more than 0.0001 rad. On seed 10038 the measured joints diverged by more than 0.01 rad on the first step. The part trajectories separated by more than 2 mm at step 81. The FLUX controller moved that bolt at most 0.26 mm from reset. [Thresholds and per-parent differences](summary.json)

## Model and supervision

The previous scaled native adapters placed 0/8 on held-out spheres and pegs and 0/2 on two training scenes. Their immediate close and reversed lift predictions motivated a short-command retrieval head. The new participant entry is `training.fastener_phase.policy:FastenerPolicy`. It runs the frozen BFL `flux_action.policy.FluxActionPolicy` vision, language and diffusion transformer using one Euler step. A forward hook takes the native UR12e action-token features before the final projection. It averages across the 16 tokens and pools the hidden dimension to 128 values.

The specialist sees these features, six measured joint positions in radians, measured opening and the public control step. It receives wrist, left and right RGB, the three corresponding goal images, and the instruction through the native trunk. A 24-dimensional learned embedding selects one of 71 recorded command chunks by nearest neighbour. A chunk contains up to six successive commanded-target increments and an absolute gripper opening. Two auxiliary heads supervised teacher phase and mean command direction during training. All **8,102 trainable values** belong to the specialist. The FLUX trunk was frozen. The state-and-clock control used the same supervision, templates and 400 updates with 1,958 trainable values.

Each training window’s own key is masked in the neighbour loss. Serving retains all training keys and their applied commands. The two successful training replays therefore demonstrate acquisition and physical execution of stored commands. They provide no estimate of unseen-layout performance. The class reads public observations at each decision and has no seed or teacher-phase input.

The two training parents, 10004 and 10006, supplied 39 and 32 decisions. Training-only quantiles set the native normalisation, and training-only statistics standardised the metric inputs. Independent parents 10038, 861214 and 861222 supplied 36, 49 and 50 decisions. The last two were successful teachers from the data owner’s separate grey-bolt validation split. This panel is conditioned on teacher success. This experiment covers clean bolt-to-tray placement. Recovery after an injected miss, other fastener types, other goals and real-arm operation remain unmeasured.

## Held-out command quality

We compared 119 of 135 teacher-forced validation windows with the same horizon across all predictors. Sixteen windows were excluded because a retrieved terminal command chunk was shorter than the other predictors’ chunks. Of the 119, 98 moving windows had a teacher joint-vector norm above 0.005 rad. Each parent has equal weight. Zero predicted motion contributes zero direction cosine. The offline hold repeats the observed opening. [Per-window measurements](commands.json) · [Parent aggregation](summary.json)

| Method | Joint MAE on moving windows | Direction cosine | Predicted / teacher joint norm | Gripper MAE on all comparable windows |
|---|---:|---:|---:|---:|
| FLUX specialist | 0.00809 rad | 0.222 | 1.93 | 0.166 |
| State and clock | 0.00852 rad | 0.505 | 2.77 | 0.181 |
| Hold | 0.00597 rad | 0.000 | 0.00 | 0.180 |

The specialist improved gripper MAE slightly over hold. Its joint commands were too large on average and less directionally aligned than the state-and-clock control. Switching only the three goal images to a different parent changed the decoded command in 7/9 teacher probes. Comparing archived Mac images with fresh AMD64 current-pack renderings at the same nine timestamps changed the decoded command in 9/9 probes despite equal float32 public joint/gripper state. The archive and live camera JPEG bytes differed in all six roles. That comparison changes both rendering platform and pack, so it cannot isolate either effect. [Probe commands](probes.json)

## Source, snapshot and compute

- **Owner and scope.** DEX-10 learning lane, under Vikkash’s integration ownership. Input commit `b53b91fca9254a34f7662fe79738d073516f79d0`. Experiment source `5d32a87458d2a899d3b416f9d6f9e3ed9d97db6c`. Owned files are the specialist harness, its Modal launcher, tests and evidence.
- **Weights.** BFL `black-forest-labs/flux-3-action-base@d540a6a8034004c43eb81758d2ca6ab645882126`, native source `black-forest-labs/flux-action@aea7863fbbbda1e282fa7bde2054e290bf09b3f8`. Specialist overlay SHA-256 `2170dcc997af9045af25007c426ba285f713f83be1af60125efa31f0a807be80`. Private Modal volume `reality-check-flux3-pilot`, prefix `runs/fastener-phase-ace7ebde2ec9/`. To reconstruct the checked snapshot, place its `head.safetensors` and `recipe.json` at the weights root alongside the staged base directory named by its full SHA. Cold reconstruction reproduced the probe actions exactly. [Recipe, model class and measured fit](report.json)
- **Data.** Frozen input index SHA-256 `cdc23611513edf37b4b9a13c6d5ab33094e3f1c4d00e5f46c27538d76be1b78a`. Its exact files are stored in `frozen_inputs/` under the same private prefix. The first three archived teachers used `4437ceb9dcab7be8e8e52ee15bed89dd37d857a3` and calibration `ab823f483316f619f091c7a2201249b8ef1f5127`. The two new validation teachers used the data lane’s native BoltToTrayTeacher. All supervision in the pilot came from live current-pack replays of their issued commands. We measured the applied target increments and recorded public six-camera observations at the decision boundary. AMD64 physics hashes differed from the Mac archive, so the paired comparison uses AMD64-local reset hashes and teacher trajectories. [Episode, journal, code and input digests](data.json)
- **Runtime and controls.** Current pack `60b22acaa2deda6b93b18d8af04e178f62a7c561`, AMD64 v13 image digest `sha256:35798e9e7beb1bad67e375b3b8b6ad4173672dd4bd72c33e182bfba9ea3850f4`. The Run 88 control used `0e7093872f5d566e50d3d9917dfa797b77c45910` with the verified calibration. One RTX PRO 6000, sandbox `sb-zRO0AziJU6axuIGA9KG0Jb`, app `ap-OSmoruMcP4W18GrjKfXtet`. Modal metered **328.0 GPU-seconds** against the 1,200-second budget. Allocation lasted 330.2 seconds after a 55.4-second queue. No retry occurred. The resource estimate is $0.47 using the team’s previously recorded sandbox rates. [Launch](launch.json) · [Metered usage](usage.json)
- **Latency.** Within each physical FLUX run, median class-action latency was 154.5–159.4 ms and p95 was 161.5–170.4 ms, including JPEG preprocessing and excluding HTTP transport and simulation. Seed 10038 took 246 calls for 360 steps because the head repeatedly retrieved short terminal chunks. The organiser self-test separately measured 35.4 seconds to load and 17.63 seconds for its first action in a fresh process. Peak allocated CUDA memory during the experiment was 25.87 GB. [Physical timing](episodes.json) · [Official self-test](selftest.txt)
- **Verification.** The initial workspace interpreter lacked NumPy. The existing scientific environment passed the baseline. After adding specialist regressions, `make check` passed with 252 tests and 32 optional skips. All three specialist tests ran. The actual offline candidate passed all ten organiser checks in the GPU sandbox. The full 1,200-step HTTP practice runner and organiser scoring were outside this diagnostic.

The next falsifiable comparison is an acquisition check on independent layouts before allowing close. It can use the same frozen teacher, stationary and Run 88 controls and measure first target contact, lift, and protective stops. The present head has no independent placement evidence to justify longer training or release.

## Reproduction

From the experiment source commit, restore the exact `frozen_inputs/` files from the private run. The launcher checks the pinned native source, calibration and engine dependency lock before allocating compute. The following command starts a new paid experiment with its own output prefix.

```sh
python -m infra.modal.fastener_phase \
  --pack /tmp/rc-pack-run88-4gbg4w7g/reality-check-practice \
  --cache /tmp/rc-modal-flux-scale \
  --inputs "$FROZEN_INPUTS" --output "$NEW_OUTPUT_ROOT" \
  --calibration /Users/vikkash/.t3/projects/reality-check-hack/.local/releases/kazy-83680c2/public-weights
```

For CPU-only evidence reproduction, copy `commands.json`, `episodes.json` and the per-variant `trace.json.gz` files from the completed run into their original relative paths. Run `python -m training.fastener_phase.summarize "$RUN_DIRECTORY"` and compare the resulting `summary.json`. Each `teacher-<seed>/observations.jsonl.gz` holds current-pack wire inputs. The per-variant JPEG sequences show the right view at each decision. The specialist and classical policies receive all six roles.
