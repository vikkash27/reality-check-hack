# DEX-16: frozen 300 development baseline repair

The original mixed-action runner advances the scripted executor's internal joint
target using the full scripted action, then transmits `0.8 * scripted + 0.2 * learned`.
The next IK calculation therefore starts from a target the robot never received.
Even the zero-prediction control accumulates this error. A two-chunk regression
demonstrates 0.024 rad drift when each scripted chunk increments a joint by
0.06 rad and only 80% is sent.

`mixer.py` tracks HOME plus the emitted increments, applies the documented joint
step and target bounds, and reconciles the live controller chain's `command`
arrays after each mixed response. It also reconciles the absolute gripper
bookkeeping. Duplicate calls return the cached response without integrating
twice. Shadow mode returns the original response untouched. Simulator state,
contacts, part poses and scores are used solely by `diagnose.py` to measure the
result; none enters the policy or target tracker.

On the original four development resets, the frozen shadow completes 1/4 with
mean score 22.438. Original zero and FLUX mixes both complete 0/4 with score 0.
The repaired zero mix completes 3/4 with mean 69.854; repaired FLUX completes
1/4 with mean 28.871. No arm stops on this panel.

The four prospective development resets were declared before their runs:
25161100, 25161101, 25161116 and 25161117, respectively in office, workshop,
industrial_bay and real_cell. Shadow completes 3/4 with mean 70.615. Original
zero and FLUX complete 0/4 with score 0. Repaired zero completes 3/4 with mean
69.516, and repaired FLUX completes 1/4 with mean 20.155. The original and
repaired FLUX mix both hit the local enforced TCP-force stop on 25161100;
shadow and zero do not stop. The TCP-force threshold is part of this local
`RC_SAFETY_STOP=enforce` experiment, rather than evidence of a judged score.

All four original shadow replays and all four original FLUX mixer replays match
the frozen initial state, all reset JPEGs, applied-action hash, terminal state,
steps, outcome and stop exactly. All five arms on each prospective reset have
equal initial state and reset JPEG hashes. The target reconstructed from sent
actions equals the simulator target exactly on every complete nonterminal chunk.
The terminal chunk's unused tail is excluded from that tracking measurement.
See [the aggregate and integrity checks](evidence/summary.json).

The shadow's misses are distinct:

- 25161000 never contacts the bolt. Approach times out at step 156; retries end
  in `missing` at 546.
- 25161001 contacts and lifts the washer above 55 mm at step 106, but placement
  remains outside the tray predicate. Its closest goal distance is 19.5 mm.
- 25161016 completes both fixture goals, at steps 345 and 649.
- 25161017 seats the nut at 387, lifts the small bolt at 531, then fails during
  the bolt lay-down/reacquisition sequence; the last descend times out at 1036.

An independent export of `CombinedPolicy` from integration commit 81ca49d is
also compared on the same four resets. It completes 0/4 and fails perception
or registration immediately. Its source differs from the frozen 7dc723c
teacher in tray registration, clipped-fixture perception, bolt handling and
nut grounding. In particular, the integration exporter lacks the frozen
teacher's registered/clipped tray and fixture fallbacks. This is a source
integration disparity, separate from the mixed-command bug. Export hashes are
recorded in [integrated-source.json](evidence/integrated-source.json).

Recommendation: carry the command bookkeeping repair into the learning owner's
gated mixer and keep comparing against the zero control. The learned correction
still underperforms that control on both development panels. These eight parents
do not justify champion promotion. No sealed panel, new demonstration dataset,
training run, official submission or external service change was performed.

## Reproduce

Use the existing participant Python, pack, calibration and frozen teacher. From
this branch's repository root:

```sh
source /Users/vikkash/.t3/projects/reality-check-hack/.local/scale-public/v1/env.sh
"$SCALE_PY" -m unittest evaluation.challengers.scale_baseline_repair.test_mixer -v
"$SCALE_PY" -m evaluation.challengers.scale_baseline_repair.suite development
"$SCALE_PY" -m evaluation.challengers.scale_baseline_repair.suite fresh
"$SCALE_PY" -m evaluation.challengers.scale_baseline_repair.report
```

The suites reject changed model weights or changed freezes and resume completed
cases. Each per-case report records phase changes and the first supported
contacts/lifts. To rerun a case, use `diagnose.py` with a fresh `--out` path;
`--mix zero --reconcile` and `--mix flux --reconcile` enable the repair.

## Handoff

Task ID: DEX-16 / 300-baseline-repair
Human owner: Vikkash Sureshkumar, evaluation/integration
Agent: Codex blind_teacher, CORE
Status: DONE
Input revision: 81ca49d9e4cb5c2bba4afc3a88d08440f28f6709
Owned paths: evaluation/challengers/scale_baseline_repair only
Expected artifact: reversible mixer repair, phase diagnosis and paired evidence
Acceptance: four scoped unit tests; exact original replay parity; matched fresh
reset/camera parity; zero reconstructed-target error
Model revision: frozen `.local/scale-fit-v1/fit-300`, FLUX npz SHA-256
857324a11cb5074443c7b7fc1688872932ca8828b097a125b650cf4283fe4248
Executor revision: 7dc723c6ce81fac35d72a179f6be42bc5663d0c3
Pack revision: 60b22acaa2deda6b93b18d8af04e178f62a7c561
Runtime: existing participant Python 3.11, MuJoCo 4.0.1, macOS ARM64, native GL
Dependencies changed: none
Remaining limitation: target reconstruction assumes no engine speed scaling;
the measured runs had exact tracking, and this is checked explicitly. This
experiment does not measure native FLUX GPU latency or official runtime parity.
Next ready task: integrate reconciliation with the learning owner's phase gate,
then compare the gated learned correction against its matched zero control.
