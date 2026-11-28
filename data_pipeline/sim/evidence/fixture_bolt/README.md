# DEX-6 · Physical M16 bolt insertion

The final development teacher seated the lying M16 bolt on **18/18** native public-profile starts of `bolt_and_nut_to_fixture`. After the fingers opened and withdrew, the official scorer reported the bolt seated, released and at rest for at least 69 consecutive steps in every run. The M30 nut stayed unmet on all 18. The two-part task score at the end of each recorded prefix was 7.5 and full-task success was false.

## Reproduce one insertion

From this branch, point the engine interpreter at the pinned participant pack. The output directory must be new. Seed 10000 exercises the normal drop. Seed 10014 exercises the raised release.

```sh
export RC_ENGINE_DIR=/Users/vikkash/.t3/projects/reality-check-hack/.local/contestant-pack/engine
"$HOME/Downloads/reality-check-practice/engine/.venv/bin/python" \
  -m data_pipeline.sim.fixture_bolt_teacher --seed 10014 --verify \
  --out "$(mktemp -d)/fixture-bolt"
```

The runner starts a local unrendered TabletopEnv, drives six bounded commanded-target increments and absolute gripper opening through the official wire parser, and replays the requested actions on fresh physics. The teacher reads part state only in this development module. No policy, training loader, server or runtime entry point imports it in this change.

## Grasp and rotation

1. The M16 model has a 50 mm cylindrical shank of radius 8 mm and a 10 mm high hexagonal head, 24 mm across flats. Body +X runs **from tip to head**. The board top is at world z = 115 mm, the bore is 20 mm wide, and the 8 mm radial chamfer opens to a radius of 18 mm. The official scorer measures both tip and bearing-face lateral error. Its tolerances are 3 mm lateral, 3 mm bearing-face height and 10° tilt.
2. Use a top pinch with the palm +Z down, +X along the shank and the pads closing on +/−Y. Aim 16 mm from the bearing face toward the tip. Approach 150 mm above the grasp, then descend to palm world z ≈ 116.63 mm (base-link z ≈ −70.37 mm). Close for 24 steps, then raise the commanded palm 270 mm. During closure the pads can touch the table. On seed 10000 the first bilateral bolt contact was on step 148, during lift. Both pads gripped the hex head.
3. On a scratch copy of the pinned arm model, solve damped least-squares IK for the palm pose. At the end of the lift, measure tip position and headward axis in the palm frame. Choose a palm rotation that maps the headward axis to world +Z and points the approach as close as possible to horizontally outward from the base. Subtract the rotated tip offset from the desired world tip to obtain the palm target. Repeat the measurement after the turn and at the standoff. The first six post-turn tip offsets spanned about [+44…+51, −1…+1, +114…+130] mm in the palm frame. This variation matters in a bore with 2 mm nominal radial shank clearance.
4. Target the tip 170 mm over the bore during rotation, then 32 mm over it at the standoff. Correct the tip position again and settle for 10 steps. If the measured tip projects outside the chamfer mouth or the headward axis is more than 5.73° off vertical, raise the target to 180 mm above the mouth, correct again and settle. Seed 10014 went from 37.08 mm lateral error before this correction to under 0.01 mm at release. Open for 24 steps, withdraw 65 mm vertically and hold open for 40 steps. Gravity and the chamfer finish the insertion.

## Matched alternatives and validation

| Experiment | Development starts | Bolt seated at end |
| --- | ---: | ---: |
| Near-head pinch, +32 mm drop, initial routine | 12 | 11 |
| Pinch 72% down the shank, +32 mm drop | 3 | 1 |
| Near-head pinch, command tip 4 mm below mouth | 3 | 3 |
| Final release check and vertical withdrawal, original cases | 12 | 12 |
| Same final code, six additional lying starts | 6 | 6 |

The two three-case alternatives used exactly seeds 10000, 10001 and 10002. The initial +32 mm routine seated all three. The below-mouth command also seated all three, but the wrist or fixture can stop descent. On seed 10000 it opened with the physical tip still 24.7 mm above the board. The original +32 mm routine missed seed 10014 when wrist 1 contacted the table, and reached the 1,200-step limit on seed 10002 during withdrawal despite an already seated bolt. The final routine completed withdrawal on all 18.

The 12 original seeds were 10000, 10001, 10002, 10004, 10006, 10007, 10011, 10012, 10013, 10014, 10016 and 10017. For the additional check we used all six lying starts from 10018 through 10027. Seeds 10020, 10022, 10025 and 10027 started with a steeply inclined bolt and fall outside this teacher's entry condition. No evaluation-bank seed was used.

Final runs took 471–641 steps. Maximum final errors were 1.94 mm lateral, 0.144 mm in height and 1.74° tilt. All 9,728 corresponding engine state hashes matched fresh replays. Engine step-clamp and speed-scaling counts were zero across the final runs. **Four of 18 crossed 150 N during rotation** (199–842 N peak). On seed 10000 the shank and right pad contacted the fixture. Runs used the standard public physics with the optional protective stop off. A collision-clear transfer remains a separate engineering task.

## Artifacts and handoff

- [Per-run results](results.csv) include both goals, end score, final errors, release geometry, force, action-stream SHA-256 and replay status. Each variant/seed directory has a `result.json` with phase-start snapshots, independent official goal states, transforms, contact pairs, meshes and runtime identifiers. The two signed-increment examples [10000](checked_release/10000/applied_actions.csv) and [10014](checked_release/10014/applied_actions.csv) preserve every applied delta and absolute opening. Every local run also emits an ignored `actions.npz` with requested rows, applied rows and hashes.
- The final source revision is `b59110b034df7de89991a97a9de2fe7846498929`. The three comparison directories were generated at `e5f3867`. On that revision use the default CLI, `--grasp-fraction .72`, or `--release-height=-.004` respectively for `above_board`, `lower_shank` and `below_mouth`.
- DEX-6, core simulation/data, started on `29aff5d`. The only owned paths are the fixture bolt teacher and this evidence directory. Runtime was the participant pack `f864e36a1fd1d948222db176a43043a7e3b8db03`, MuJoCo 4.0.1, Python 3.11.15, Apple M4 Pro. Final native rollouts consumed 34.9 seconds before replay. No cloud compute, model weights or dataset download was needed. HTTP timings and judged performance were outside this in-process experiment.
- The public-observation worker can transfer the head-pinch geometry, waypoint sequence and release check. It will need to estimate the signed bolt axis, tip and bore from camera observations. The simulator's part poses and contact flags are development labels.
