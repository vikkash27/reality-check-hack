# Public diagnostic pressure suite

Teammate 4 owns evaluation design and promotion evidence. Vikkash owns the launcher and compute allocation. The suite runs the two supplied public tasks through the unmodified official image-based practice launcher. Local runs can execute during the shared EngineExchange cooldown.

The four-case `pressure_screen` supports short development cycles. Its predeclared seeds are 2060 and 2005, each on both public tasks. Seed 2060 has a standing tray bolt in the workshop. Seed 2005 has a washer in the office. Both fixture cases have a leaning small bolt and a nut on edge. The screen has its own case count and suite digest.

The 64-case `pressure` suite is intended for overnight diagnosis and paired candidate evaluation. It uses 32 public seeds on each task, balanced to eight cases per task in each of the workshop, office, industrial bay and captured real-cell rooms. Its tray cases comprise eight leaning bolts, eight standing bolts and sixteen washers. Its fixture cases comprise sixteen leaning-bolt-only cases, ten edge-nut-only cases and six with both hard poses. Actual sampled scenes include zero, one and two clutter objects.

The selection raises the frequency of difficult public start poses. Every fixture case contains a leaning small bolt or a nut on edge. The public defaults assign each of those poses roughly 30% probability. The tray suite gives every bolt a leaning or standing start, where the public default assigns half its bolts a lying start. Instructions, fixture offsets, camera jitter, lighting, clutter and room come from the public seed streams. These annotations stay in the evaluation process. The policy receives the organiser's ordinary observation envelope.

## Fixed cases and data boundaries

[configs/stress_suite.json](../configs/stress_suite.json) stores every task/seed, actual sampled start pose, instruction, room, clutter count and fixture pose. Selection started at seed 2000 and used public layout generation, with two leaning-bolt, two standing-bolt and four washer cases selected per room. Every selected seed also supplies a difficult fixture case. Outcomes from candidate policies played no part in selection.

These seeds are disjoint from the quick, promotion and untouched-final banks. Exclude them from demonstration generation, corrective-data collection and model fitting. The pressure cases and instructions have been inspected during development. Preserve `final_untouched` for final selection. The four-case screen is a declared subset and carries separate results. Comparing the screen with a full pressure bank is rejected.

Use only `bolt_to_tray` and `bolt_and_nut_to_fixture`, with the public variation profile. The organiser's private task packs and private evaluation profile remain outside this workflow. Current public cases cannot establish hidden-task coverage.

## Verified SimReady assets and room loading

The supplied pack is pinned to `f864e36a1fd1d948222db176a43043a7e3b8db03`. Its vendored fasteners and three furnished rooms originate from `projectsim/simready-hardware` at `827f45cdffe63ae699351fdba58c50de73e4d40a`, under CC-BY-4.0. Preserve the organiser's attribution files when redistributing these assets.

- `engine/rc_engine/assets/fasteners/VENDORED.md` describes the converted ISO bolts, nuts and washers, simulator colliders and original part dimensions.
- `engine/rc_engine/assets/rooms/VENDORED.md` maps `workshop`, `office` and `industrial_bay` to their source scenes and documents the USD conversion.
- `engine/rc_engine/assets/rooms/real_cell/VENDORED.md` describes the organiser's venue capture from 27 November, including LiDAR scans, projected side-camera surfaces and panorama.
- `engine/rc_engine/tasks/rooms.py` loads each room's `room.json`, meshes and textures. `add_rooms()` adds all four to the scene, and `RoomSwitch` shows the seed-selected room. These room geoms have no collision affinity or mass. Their lighting and backdrop affect the policy's images.
- `engine/rc_engine/tasks/variation.py` samples the public room stream. `engine/rc_engine/assets/variation/public.json` names all four rooms and the allowed variation ranges.

A separate Python process in the existing engine container loaded all four rooms and compiled their combined MuJoCo scene with 60 room geoms. It sampled all 64 cases using `TabletopEnv._draw_episode()` and checked the actual layout after the leaning-pose fallback. The recorded suite therefore uses actual sampled poses. This audit performs no HTTP reset and leaves the running server's episode state untouched. It establishes room compilation and scene generation. Rendering and task execution require practice runs.

Reproduce the audit against a running container built from the supplied pack.

```sh
python3 -m evaluation.stress_suite audit --engine-container rc-team-engine-f864e36
python3 -m evaluation.stress_suite plan --screen
```

The audit expects all four rooms, 60 compiled room geoms and exact agreement with all 64 stored layouts. Source-file SHA256 values in the suite pin the public tasks, variation ranges and sampler implementation. The runner verifies those local files before launching practice. The engine HTTP readiness endpoint omits its source revision, so `--engine-revision` is an operator assertion. Its default is the pinned pack SHA. Verify the actual running engine's build before pairing results from another host.

## Run the screen or full bank

Use a dedicated idle engine. The engine supports one active episode. The benchmark console serialises its own jobs. Coordinate CLI jobs with the runtime owner so two runners cannot reset the same engine concurrently.

```sh
python3 -m evaluation.stress_suite run \
  --engine http://127.0.0.1:18091 --candidate vision_ik \
  --revision FULL_40_CHARACTER_POLICY_COMMIT \
  --screen --output .local/runs/vision-pressure-screen
```

Omit `--screen` for all 64 cases. Use a new output directory for every candidate. A `hold` candidate uses `.local/weights/contract-smoke`. A `vision_ik` candidate defaults to the tracked `evaluation/fixtures/vision_ik_snapshot` and exports the scripted controller directory as the policy root. This controller has no learned parameters, and its nonempty snapshot meets the launcher's snapshot check.

To evaluate Kazy's committed release or a complete FLUX snapshot, provide the local source checkout and snapshot explicitly.

```sh
python3 -m evaluation.stress_suite run \
  --engine http://127.0.0.1:18091 --candidate release \
  --policy-repo /absolute/path/to/release --revision FULL_40_CHARACTER_POLICY_COMMIT \
  --weights /absolute/path/to/immutable/snapshot \
  --screen --output .local/runs/release-pressure-screen
```

Add `--policy-subdir controller` if that committed directory contains the selected root manifest. The source checkout, revision and subtree are recorded separately from the staged commit. The trusted team Dockerfile and launcher supply the runtime.

For a cheap pipeline probe, add `--case-limit 1 --max-steps 16`. This runs the first selected case and marks the protocol modified. A capped or incomplete probe cannot pass the full screen or full suite gate.

## Scoring and promotion evidence

Every full episode uses three current and three goal camera views, the public profile, three warmup acts, a ten-second individual request timeout and a 60-second cumulative act gate. The engine controls the full 1,200-step / 60-simulated-second episode. The official report's `act_budget_s` remains its hardcoded 90. The saved context separately records the effective settings. Physical safety-stop behaviour comes from the engine's readiness report.

The official scorer remains authoritative for each episode. Scores can exceed 100 through the completion-time bonus. The comparator's canonical validation checks the task breakdown, total, exact cases and scored policy failures. A scored policy failure can have a null raw score and contributes zero diagnostic points. Infrastructure failures leave the group incomplete and fail the run.

The strict diagnostic overlay requires success, zero clamp events, zero held steps, no policy failure and at most 60 cumulative act seconds. It preserves the raw official score. Completing all requested episodes can yield `status=complete` while manipulation success or strict gates fail. A partial or capped run has `full_suite=false`.

Output artifacts include the following.

- `suite.json` stores the exact case manifest.
- `summary.json` reports live progress, completed cases, official-score means, strict-gate outcomes and annotated case rows. This file is a derived public diagnostic summary.
- `groups/TASK-ROOM/report.json` preserves each official launcher's unmodified stdout JSON. Cases are grouped by task and natural room for eight launcher calls in the full suite.
- Each group retains `practice.log`, `command.json`, `source.json`, `context.json` and an `artifacts.json` link to the launcher's journals and exported work directory.
- Context binds the report digest, source/staged commit, weights manifest, suite digest, runtime image digest, engine readiness and asserted engine revision. Snapshot checks before launch and after each group detect weights changing during a run.

Pair two complete runs of the same suite and runtime settings.

```sh
python3 -m evaluation.stress_suite compare \
  .local/runs/baseline-pressure-screen/summary.json \
  .local/runs/candidate-pressure-screen/summary.json
```

Inspect completion gains and losses, score change and strict success change together with case journals. Preserve the deployable champion while diagnosing regressions. These diagnostic comparisons support the existing quick, promotion and untouched-final evaluation process.

## Verification status

The source audit sampled all 64 layouts and compiled all four room asset sets in the local MuJoCo engine container. Ten focused unit tests cover suite boundaries, the separate screen identity, 105-point scores, nullable scored policy failures, infrastructure failures, strict gates, incomplete/capped runs and release argument construction. Run them with the command below.

```sh
python3 -m unittest discover -s tests -p test_stress_suite.py -v
```

Full 64-case scored rollout evidence and representative RTX PRO 6000 model latency remain pending. macOS Docker Desktop uses the pinned ARM64 image with CPU inference. Check the exact candidate on amd64 GPU hardware before using its latency or memory measurements for a judged release.
