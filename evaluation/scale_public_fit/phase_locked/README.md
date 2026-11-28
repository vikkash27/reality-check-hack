# DEX-12 phase-qualified 300-fit repair

The fixed controller restores full placements with the existing 300-parent model and preserves bounded command-target accounting. It remains experimental because the matched zero and state controls complete more development cases.

## Measured outcome

The original raw mixture completed 0/4 development cases, with failures before a supported 10 mm lift. The final phase-qualified FLUX arm completed 2/4 development cases and 3/4 additional fresh cases. Classical completed 1/4 and 3/4. Matched zero completed 3/4 and 3/4, RGB 2/4 and 3/4, and state 3/4 and 3/4. All eight final FLUX episodes produced a bilateral-contact lift above 10 mm for at least one required part. Those lifts are progress evidence, and whole-task completion remains the outcome.

Development FLUX scores were 100.778 for bolt-to-tray, 3.617 for washer-to-tray, 82.885 for the first complete fixture and 7.5 for the second fixture. Matched zero's development mean was 71.254 versus FLUX's 48.695. On the four fresh layouts the means were 71.386 for both, with an approximately 0.0002-point FLUX advantage that supplies no material promotion evidence. State remains a stronger development control at 3/4 and mean 71.572.

The model materially altered 226 applied development rows and 268 fresh rows relative to the matched-zero action at the same observed state. On development bolt it placed the part for 100.778 points versus zero's 96.361, and on the first fixture for 82.885 versus 82.817. These local gains coexist with the lost washer completion. The full control comparison rejects a learned promotion.

## Mechanism and two bounded experiments

The raw mixer emits 80% executor increments plus 20% predicted increments. The executor integrates its original increments internally, so physical targets and its target history diverge. Absolute gripper predictions also modify approach, closure and release timing. An independent phase audit found that all four original mixed trajectories failed before a supported 10 mm lift.

`PhaseLockedCorrection` carries the actually sent joint-target offset relative to the executor. That offset stays inside 0.015 rad per joint. Its matched zero arm reproduces the pre-existing bounded-zero control's development scores and step counts. Floating-point multiplication order differs, so its applied-byte and terminal-state hashes differ from the earlier implementation. Each newly paired control is simulated and recorded independently. The classical control exactly reproduces the earlier development applied-action and terminal hashes.

The first fixed experiment admitted learned motion during high-clearance approach, orient, lift, transfer and retreat when predicted and executor gripper states agreed and the two summed joint directions had cosine at least 0.5. Public palm height had to exceed the published tabletop by 0.12 m. Learned grip predictions qualified joint authority. The absolute grip command retained the bounded zero control's observed-opening lag, clipped to 0.04 opening units.

That version completed 2/4 development cases and all four of its predeclared fresh cases. The development washer achieved 189.83 mm bilateral lift, then missed placement. Model-driven offsets were present during lift, transfer and release unwinding. This motivated one causal phase ablation.

The final version grants learned authority only during high-clearance approach and orient while both executor and model command an open gripper of at least 0.8. Closure, lift and placement use the matched-zero target-offset rule. The washer still missed placement despite a 189.80 mm bilateral lift. Its failure therefore persists after removing post-grasp learned authority. The evidence does not isolate the remaining error to one visual fit or contact parameter.

No blend-strength sweep, additional fitting or new demonstrations were used. The tested model is the existing six-camera KinoVAE patch-embedding LoRA and action head in `flux.npz`. The two comparators use the existing same-data RGB and state fits.

## Inputs and evaluation boundaries

Input code is `16b18eef10520b273d923910638192ed1d6123d6`. The fit contains exactly 300 verified training parents. Model digests are frozen in each evidence manifest. FLUX is `857324a11cb5074443c7b7fc1688872932ca8828b097a125b650cf4283fe4248`. Its fitting, weights and preprocessing were unchanged.

The existing development parents are 25161000/25161001/25161016/25161017. The first experiment declared fresh parents 27193400/27193401/27193416/27193417. The causal ablation declared another fresh block 27193500/27193501/27193516/27193517 before its rollouts. Each block uses office, workshop, industrial_bay and real_cell respectively. None intersects the fit's parent list. No promotion or sealed cases were opened.

Across two experiments there were 80 full physical rollouts on 12 unique parents, including repeated original development parents and five controls per experiment. Each arm had a fresh policy and physical state. Initial physics and all six JPEG hashes matched for every same-case comparison. The stock current pack was 60b22acaa2deda6b93b18d8af04e178f62a7c561 with safety enforcement enabled. There were zero protective stops and zero action clipping rows across all 80 episodes. Maximum commanded increments were 0.031504 rad in v1 and 0.030030 rad in v2. Across all v2 controls, peak TCP force was 50.14 N.

Inference receives instruction, three current and three goal JPEGs, proprioception and the executor's phase computed from those observations. Contact, part pose, goal predicate and safety measurements are evaluator-only and are marked under `offline_only` in the step journals. No simulator truth enters the controller.

## Participant and checks

The experimental entry point is `training.scale_public_fit.phase_participant:PhaseLockedPolicy`. It loads the frozen `flux.npz` alongside the existing calibration and classical executor. It caches each episode/step response, returns defensive copies and resets model goal and correction state on a new episode. A lock serializes stateful calls.

Eight focused tests cover existing scale behavior, bounded target accounting, matched zero, phase/gripper rejection, material learned action authority, repeated requests and episode reset. The exact new participant loaded the frozen model in the organiser self-test, ending with 13 passed, one skipped and ALL PASS. The current-pack scaffold check passed 281 tests with 16 skips. These are local ARM64 checks. Judged-image execution, GPU latency and deployment memory remain unmeasured.

## Reproduce

Use the published collector's local environment variables and its verified loader. Set FIT to the immutable `fit-300` directory and LOADER to the archived `src/data_pipeline`. Run from this branch, using a fresh OUT directory. The runner uses two CPU physics workers by default and rejects reused output directories.

```sh
source /Users/vikkash/.t3/projects/reality-check-hack/.local/scale-public/v1/env.sh
export PYTHONPATH="$PWD:$PWD/rc_sdk:/Users/vikkash/.t3/projects/reality-check-hack/.local/playground/cv413"
FIT=/Users/vikkash/.t3/projects/reality-check-hack/.local/scale-fit-v1/fit-300
LOADER=/Users/vikkash/.t3/projects/reality-check-hack/.local/scale-fit-v1/src/data_pipeline
OUT=/tmp/phase-locked-300-new-run
"$SCALE_PY" -m unittest training.scale_public_fit.test_scale training.scale_public_fit.test_phase_locked -v
"$SCALE_PY" -m evaluation.scale_public_fit.phase_locked.run "$FIT" "$OUT" "$LOADER" --workers 2
"$SCALE_PY" -m evaluation.scale_public_fit.phase_locked.selftest "$FIT" /tmp/phase-selftest-new.txt
make check PYTHON="$SCALE_PY"
```

`evidence/v1` and `evidence/v2` contain immutable pre-run code/model/case freezes, all terminal rows, summary and receipt hashes. The first version is commit f258025. The final controller and second evaluator are commit b2dd80c. All compressed step journals remain in the receipt's local trace directories. A logging-only correction removed a per-step contact-name field that had included empty target keys through defaultdict access. The first-pad, bilateral and lift summaries were calculated from actual nonempty pad sets and are preserved. Future journals filter those empty keys correctly. No model weights or demonstrations are committed. The actual participant self-test log is included.

## Handoff

DEX-12, Vikkash integration owner, core evaluation and controller repair. The branch owns new phase-qualified modules, focused tests and this bounded evidence only. Original fitting, participant, model files, executor and all teammates' work were preserved. No new model was trained, no Modal compute was consumed, no official submission was made, and the promotion comparison did not qualify an export. The measured next learning problem is approach accuracy and grasp geometry on the washer, with a stronger same-data state control already available for comparison.
