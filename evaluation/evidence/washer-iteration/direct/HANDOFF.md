# Learned action head on the washer development regression

**Research result.** On the exact development start (seed 7792101), the frozen visual and latent model with the new action head contacted the M33 washer at step 74, lifted it 190.98 mm and released it at rest in the tray at step 190. Native score was 101.5896. The organiser protective stop was enabled. Peak step-averaged force was 1.2895 N, momentum 4.4194 kg m/s and power 25.4982 W. The evaluator recorded zero TCP-speed scalings, elbow-speed scalings, joint clamps and violations. Cumulative native policy call time was 0.0133 s. A single rehearsed development layout establishes one reproducible settlement.

## What actually predicts movement

The frozen research actor infers two image points from the three current and goal photo pairs on its first observation. It maps wrist-image points to a part and destination estimate. The frozen endpoint bank and transition network subsequently use its latent state, text, measured state and command history to choose a seven-value endpoint. The original research decoder converted its joint error to increments with a hand-specified numerical rule.

The replacement head receives the resulting six joint errors. Two radial interpolation features per joint create twelve inputs. Training fits a 12 × 6 matrix for the six motor outputs, a separate aperture bias and coefficient, and the radial bend. The bend estimated from training data was 0.1680000842 rad. Each output is restricted to the organiser's joint and gripper bounds. The policy repeats the same seven learned values six times per decision. There is no call to the original motor decoder. This is distillation of its behavior into a constrained function class. The upstream endpoint bank, the frozen recurrence and the one-time visual localization still supply the task structure. The separate unconstrained pure VLA has a different architecture and evidence. [All coefficients, source hashes and measured outcomes](receipt.json)

## Training and failures

An initial fit used 1,852 six-tick decisions from 46 safe successful geometric-teacher parents in the existing actor training directory. In the dense and diagonal fits, endpoint error came from the frozen actor, while the target command came from a different controller. A shared-axis fit and an agreement-filtered fit tested that mismatch. All four failed to settle and crossed the force threshold. They remain recorded as rejected experiments.

| Applied-action training variant | Target contact step | Maximum lift | Outcome |
|---|---:|---:|---|
| Dense | 74 | 193.14 mm | 179.32 N protective stop at step 459 |
| Independent diagonal | 113 | Less than 0.01 mm | 165.39 N stop at step 406 |
| Shared gain | None | Less than 0.01 mm | 155.55 N stop at step 857 |
| Shared gain, endpoint-agreement filter | 62 | 191.60 mm | 167.28 N stop at step 579 |
| Frozen actor as training teacher | 74 | 190.98 mm | Correct release and settled placement at step 190 |

For the final fit, the collector executed the frozen learned actor on 24 newly sampled training-only starts, seeds 49709200 through 49709223, across four rooms and three fastener families. It recorded the inferred errors and actual engine-applied target increments with the absolute gripper command. Fourteen safe, successful parents qualified. The predefined parent split assigned 417 decisions from 11 parents to fitting and 125 from three to local label validation. Five force-stop parents and five other incomplete parents were excluded. The development regression was used solely for closed-loop measurement. These successful training parents are selected easy examples and do not establish broad success. The six validation joint mean absolute errors were each below 1.2e-9 rad, and the aperture mean absolute error was 0.00406. The common physics and observation hashes in the receipt establish matched development resets. [Exact parent receipts and output coefficients](receipt.json)

## Reproduction and ownership

Task LEARN-WASH-2 is owned by Vikkash. Input integration revision was `584f39fa0507e0676a8cf2ee47b66126cbf7304d`. The frozen endpoint and transition model SHA-256 is `d430b8fa594170dfb19e4a18110bc684815f7a264d69ea84aaa4c1d1c0b1dfbb`. The additional action head is `73a51460fa3cce3b74cb5f94baf5bb84889c092b17a75c386d7483c8d9389bac`. The exact submission-style entry point is `direct_policy:DirectActor`. Stage `direct_policy.py` and `manifest.json` with sibling `actor.py` and `vision.py` from the frozen actor directory. Supply the exact `model.npz`, `direct.npz` and `config.json` in the weights directory. All new training and model bytes remain local. Code and per-output evidence are suitable for the project handoff.

The following paths are relative to this managed worktree.

| Artifact | Location |
|---|---|
| Staged importable source with organiser scripts | `.local/washer-iteration/direct/staged-source/` |
| Frozen combined weights, config and fit receipt | `.local/washer-iteration/direct/distilled/` |
| Training-only native teacher recordings | `.local/washer-iteration/direct/actor-teacher-train/` |
| All commands and physical diagnostics | `.local/washer-iteration/direct/distilled-washer/trace.json` |
| Six-view current and goal replay | `.local/washer-iteration/direct/distilled-washer/six-views.gif` |
| Organiser cold self-test log | `.local/washer-iteration/direct/distilled-selftest.log` |

Starting at the project root with the team's local actor environment, the following commands reproduce into fresh directories.

```sh
source .local/washer-iteration/actor/env.sh
export PYTHONPATH="$DIR:$PYTHONPATH"
src=evaluation/evidence/washer-iteration/direct
output=.local/washer-iteration/direct/reproduction
mkdir -p "$output"
"$NP" "$src/collect_distill.py" "$OUT/v1" "$output/train" --count 24 --workers 4
"$NP" "$src/fit_distill.py" "$output/train" "$OUT/v1" "$output/weights"
"$NP" "$src/rollout.py" "$output/weights" "$WASH" "$output/washer"
```

The cold organiser self-test loaded the exact combined weights on this Mac and returned `ALL PASS`. The first real six-row action took 18 ms and 13 checks passed. The optional FastAPI example skipped because the local environment lacked FastAPI/Uvicorn. Integration owns paired transfer scoring, exact v13 runtime qualification and any later release decision. No competition submission or weights upload was performed.
