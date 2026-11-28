# Shared architecture

## What exists at scaffold stage

The repository begins with the organiser's starter, SDK, sample observations and self-test. The team wrapper exposes a backend boundary. Its explicit `hold` backend checks loading and action formatting without model dependencies. `flux` loads an explicit UR export via LeRobot or the BFL runtime. Export validation and boundary tests pass locally. Pretrained-weight and rollout validation remain open.

The scaffold does not contain trained FLUX weights, a finished training pipeline, cloud jobs or benchmark scores. Read `README.md` for the checks actually run.

## Submission path

The root `manifest.json` selects `policy.entrypoint:TeamPolicy`. The organiser runtime supplies the HTTP server and echoes request identifiers. `TeamPolicy.load()` reads `policy_config.json` from `/weights` (or the explicit local `RC_WEIGHTS_DIR` override), selects the configured backend and loads its local assets. `act(obs)` obtains backend commands, validates/packages them and returns the action object.

| Boundary | Owner | Contract |
|---|---|---|
| HTTP → policy | Runtime | Organiser schema 3 envelope; preserve episode ID and step semantics |
| Observation → backend | Learning | Instruction, current/goal views and proprioception; preprocessing recorded with export |
| Backend → wrapper | Learning + runtime | 1–16 rows × 7: six commanded-target increments in radians plus absolute gripper opening |
| Wrapper → runner | Runtime | Legal `joint_delta` or `action_chunk`; finite values; repeat-request consistency |
| Data → training | Data + learning | Explicit action convention, timestamps, camera order, grouped split and versioned transforms |
| Training → evaluation | Learning + evaluation | Immutable complete export, code/configuration and data revisions |
| Evaluation → selection | Evaluation + integration | Paired results, failure cases, request budget and reproducible deployment evidence |

The wrapper logs bounded per-episode command-clipping diagnostics so local clipping remains visible even when runner clamp counters see already bounded values. These logs are not runner-side speed or target-limit measurements.

The wrapper's finite/range checks do not reproduce the simulator's Jacobian-based speed scaling or constitute real-arm safety control. If a later backend tracks commanded targets, it must handle the documented applied-action boundary and episode resets explicitly.

## Repository areas

| Path | Purpose |
|---|---|
| `policy/` | Code imported by the judged policy |
| `training/` | Development-time training, resume and export |
| `data_pipeline/` | Download, audit, conversion, generation and curation |
| `evaluation/` | Case manifests, evaluation orchestration and result comparison |
| `infra/modal/` | Development compute launchers and resource configuration |
| `scripts/`, `tools/` | Local checks, setup, practice and packaging helpers |
| `configs/` | Small versioned settings and source pins |
| `docs/competition/` | Uploaded organiser documentation/runtime snapshot |
| `docs/team/` | Current owners, tasks, handoffs and overnight plan |
| `planning/` | Broader research and proposed experiments, subject to newer source corrections |
| `.local/` | Ignored local pack, caches and development artifacts |

Import the supplied archive with `tools/import_participant_pack.py --archive PATH`. The full simulator lives under ignored `.local/contestant-pack`; it is not part of the judged policy payload. Keep model snapshots and large datasets outside Git.

## Learning and data path

Start from FLUX.3 Action with a UR embodiment and a deliberate action-label mapping. Fit statistics on training episodes only. Native simulation supplies coherent scene variation and generated trajectories. Goal conditioning uses the three current and three goal views at inference; real-data goal labels require an audit before constructing training pairs.

The data pipeline publishes immutable manifests. The trainer consumes one revision, exports complete snapshots to unique paths and only then marks an export ready. Evaluators never read a checkpoint while it is still being written.

## Development and deployment environments

Local smoke tests can run on a laptop. `make check` validates scaffold plumbing. `make model-check WEIGHTS=/path/to/export` rejects hold and exercises actual FLUX snapshot load/act; only core implementation agents run that potentially heavy gate. Native engine/policy runs are useful development checks. The judged image remains the compatibility gate: no runtime network, no installation, models under `/weights`, writes under `/scratch`. Native Modal orchestration and exact Docker-based practice are different checks and must be labelled accordingly.

Each evaluation shard has its own simulator and stateful policy instance. Training, evaluation and data generation use independent allocations. GPU rendering and policy inference can contend when colocated; isolate them for comparable latency measurements.

## Extension points

Recovery examples, goal conditioning and native variation are the first improvement paths. BFL/Cosmos appearance variants, a progress critic or candidate ranking belong in separate modules/configurations and require matched rollout evidence. Preserve the champion's simple path while a challenger is under evaluation.

Competition facts: [API](competition/docs/api.md), [rules](competition/contestants/RULES.md), [practice](competition/contestants/PRACTICE.md), [submission](competition/contestants/SUBMIT.md), [runtime notes](competition/contestants/KNOWN-ISSUES.md).
