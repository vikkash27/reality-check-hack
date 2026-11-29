# C — MOD-EXPERT

Task MOD-EXPERT; human owner Vikkash; CORE. Input a5d812c247e9dd159aba339d7578d69693b02e86. Branch data/mod-expert-recorder. Owned paths: data_pipeline/modular_coverage expert/recorder, training/modular_imitation, this lane. Working independently; coordinator integrates.

## Callable interface for D

`from data_pipeline.modular_coverage.teacher_adapter import ExistingTeachers` then `teacher = ExistingTeachers(env, mujoco)` after reset. `teacher.act(step)` returns `(np.ndarray[7], phase_string)`: six commanded-target increments, absolute gripper. Call once per physical step; wrapper reads exact env.target on each action. Requires simulator truth; never an entrant observation-only policy.

Existing baseline routes: lying bolts to tray; lying M16 bolts to bore; flat nuts to matching hex pocket; sequential combinations of these. 21/71 potential routes, 15/51 training routes; all require physics measurement. Unsupported scenes raise `UnsupportedScene`.

For planned recording: `training_parents(bundle, engine, task_id, profile, count, offset)` from selection, then `record_parent(bundle, engine, parent, NEW_output, max_steps=1200)` from recorder; set RC_SAFETY_STOP=enforce. Bundle configs/modular_coverage. Engine available in modular-integration/.local/contestant-pack/engine. Recorder currently has known duplicate mkdir defect; fixing before physical run. Failed attempts remain excluded. No training launch or broad demo sweep.

## Acceptance

Run focused recorder/validator regressions; then native new-pack safety-enforced physics; replay accepted trajectory rendering three views; actual LeRobot v3 conversion/reload equality; audit J6 source discontinuities before real-data changes. Fallback training preflight/resume remains an independent check, never evidence of a trained model.

## Current status

Inspected handoff and narrow sources. Confirmed duplicate mkdir prevents all recorder attempts; validator excludes failures only after requiring instruction/phrase metadata; immutable conversion partial-output and preflight/resume need scrutiny. Locating reusable local dependencies. No cloud/GPU jobs launched.

## Recorder and fallback milestone

Fixed duplicate mkdir and explicit unsupported accounting. Failed early/short traces are excluded before requiring successful-only phrase/instruction metadata. Accepted frames require applied status and consistent optional pre-action targets. Focused CPU admission/history tests pass.

Native new-pack baseline: 12 planned public-profile attempts across six tasks; 3 succeeded (M16 tray seed2000000:256steps,Q1; M24 tray2010002:275steps,Q1; M30 pocket2140000:521steps,Q0.4371). Six unsupported starts; M16 hole J3 protective stop; both M36 pocket runs TCP force stops. Full per-case evidence /private/tmp/c-expert-baseline.json.

Actual safety-enforced M16 tray recorder:256steps,score97.2882,Q1,accepted,exact state-hash replay,all six current/goal views rendered. Artifact /private/tmp/c-expert-record-native-v1. LeRobot0.7 conversion succeeded to /private/tmp/c-expert-lerobot-native-v1/train (v3.0,20Hz,256frames). Reload comparison underway. Installed training API probe passes on CPU (CUDA0; no GPU certification). Isolated environment /private/tmp/c-expert-lerobot. No training launched.

## Expert extension interface for D

New opt-in `from data_pipeline.modular_coverage.expert import SimulatorTruthExpert`; same `(env,mujoco)` constructor and `.act(step)->(finite7,phase)` interface as ExistingTeachers. Adds dimension-aware lying M24/M30 bore plans and flat nut/washer tray or washer bore plans. Baseline remains `ExistingTeachers`. Extensions are experimental pending paired physical measurements. Upright/leaning starts, edge nuts, standing-tray and washer stacking remain explicit unsupported.

Candidate6ec2f2b added native successes for flat nuts to tray: M24 seed2030000 (388steps,Q1), M30 seeds2040000/1 (432/419steps,Q1). Initial M36/washer lower phases hit force stops; increasing clearance for a paired correction. Candidate v1 remains preserved. Real local human data located at ~/.cache/reality-check-data/raw/reality-check-dataset@39a058fa; inspecting read-only, no correction applied.
