<img src="assets/icon.svg" width="64" height="64" alt="">

# reality-check-hack

Shared workspace for **Vikkash Sureshkumar and three teammates**: [github.com/vikkash27/reality-check-hack](https://github.com/vikkash27/reality-check-hack). We are building for the UR12e / Robotiq 2F-140 challenge on 28–29 November 2026. Our primary model is **FLUX.3 Action**. The uploaded participant pack is the authority for the interface and runtime.

## Start here

1. Use `main` for shared work. Follow [TEAM_START.md](TEAM_START.md) to run the checks and start an owner task.
2. Assign the three teammate names in [roles](docs/team/ROLES.md).
3. Run `make check` with Python 3.12. With uv, use `make check PYTHON="uv run --python 3.12 python"`.
4. Give the lead agent [START_LEAD_PROMPT.md](START_LEAD_PROMPT.md), then take ready tasks from [the task board](docs/team/TASK_BOARD.md).

**Current status.** Kazy's scripted bolt-placement baseline is in the official submission pipeline. The team has run a real FLUX forward/backward update and reloaded its action projection on the pinned GPU runtime. The local playground uses the competition arm and fasteners, with reproducible failures, corrective demonstrations and a held-out task matrix. [Open the Mac playground](http://127.0.0.1:8771/) · [Setup and task coverage](docs/PLAYGROUND.md) · [Team status](docs/team/TASK_BOARD.md).

**First submission.** Kazy owns the scripted baseline and its first pass through the submission pipeline. Vikkash coordinates the shared hourly slot. Record the exact code and model revisions, acceptance timestamp and result on the [task board](docs/team/TASK_BOARD.md#first-submission--kazy).

**Team board.** Track work and evidence in [Dexterous Linear](https://linear.app/dexterous-reality-check/project/reality-check-robotics-hackathon-46b384385f9a).

**Model comparison.** Compare planner decisions, replay a real robot episode on the Mac and inspect the paired washer failure in Rerun. [Mac tester](http://127.0.0.1:8772/planners.html) · [Hosted results](https://reality-check-benchmark-lab.vikkash27.chatgpt.site/planners.html) · [Architecture and evaluation gates](docs/ARCHITECTURE.md).

**Benchmark console.** Run the Mac console with `make local-engine` and `make bench`. Open saved results in the hosted viewer or run the public and pressure suites locally. [Benchmark guide](docs/BENCHMARK_CONSOLE.md)

## Four owners

| Owner | Owns | Primary paths |
|---|---|---|
| Vikkash — integration/runtime | Shared contracts, packaging, compute and submissions | `policy/entrypoint.py`, `policy/actions.py`, `tools/`, `infra/modal/`, `manifest.json` |
| Teammate 2 — learning | FLUX, training, exports and model experiments | `policy/backends/flux.py`, `training/` |
| Teammate 3 — simulation/data | Real-data audit, command conversion, simulator demonstrations and augmentation | `data_pipeline/` |
| Teammate 4 — evaluation | Seed banks, comparisons, Rerun and failure analysis | `evaluation/` |

The [role map](docs/team/ROLES.md) defines 13 core capabilities and their handoffs. Cover them with the four humans and Codex/Cursor/Antigravity workers as tasks become ready; thirteen simultaneous threads are optional. Core workers own heavy implementation and operate training, generation and evaluation on Modal. Writers use separate worktrees and output paths. Vikkash coordinates the official submission cooldown.

**Devin: optional 2–50 lightweight QA sessions.** Use it for cheap regression checks, manifests/metadata, logs, documentation and existing-result consistency. Reports go to core owners for fixes. Devin does not train, provision GPUs, generate data, deploy, submit or merge. See [QA_PLAYBOOK.md](docs/team/QA_PLAYBOOK.md).

## Critical data distinction

The live `v3.0` dataset audit resolved to `39a058fa` with 90 episodes and 22,410 rows. Its first six action values are the next measured joint pose, followed by the current gripper command. The event expects increments to the commanded target and an absolute gripper command. DATA-01 and ML-01 are validating proxy increments through replay. The real dataset has no precomputed goal views. [Data contract and revision](docs/DATA_CONTRACT.md#observed-at-the-resolved-revision)

## Commands

| Command | Purpose |
|---|---|
| `make doctor` | Local prerequisites and imported-pack status |
| `make check` | Actual hold load/act, official self-test, unit tests and source preflight |
| `make model-check WEIGHTS=/absolute/path/export` | Core-owned actual-model load/act check; rejects hold configuration |
| `make smoke` | Official contract self-test with explicit hold configuration |
| `make test` | Focused unit tests |
| `make pack PACK_ZIP=/absolute/path/reality-check-contestant-pack.zip` | Import the supplied pack into ignored `.local/` |
| `make smoke-weights` | Create explicit local smoke configuration |
| `make serve` | Serve the smoke policy locally on port 8080, after smoke-weights |
| `make serve WEIGHTS=/absolute/path/snapshot` | Serve a complete local model snapshot |
| `make practice WEIGHTS=/absolute/path/snapshot` | Official Docker practice after setup and a Git commit |
| `make preflight` | Cheap repository checks; official practice remains authoritative |

See [PRACTICE_LOCAL.md](docs/PRACTICE_LOCAL.md) for setup. The wrapper defaults to a conservative 60-second cumulative request gate; the uploaded pack documents 90 seconds. Current dashboard limits govern judging.

## Workspace

- `manifest.json`, `policy/`: submitted entry point and stable backend boundary.
- `rc_sdk/`, `scripts/selftest.py`, `scripts/sample_obs/`, `examples/`: preserved organiser development components.
- `docs/competition/`: authoritative documentation snapshot and runtime pins.
- `docs/team/`: ownership, task board, overnight plan and handoff formats.
- `training/`, `data_pipeline/`, `evaluation/`, `infra/modal/`: implementation workstreams.
- `configs/`: versioned configuration and participant-pack provenance.
- `planning/`: earlier research with updates; current pack corrections take precedence.
- `runs/`: run-record conventions; large outputs stay outside the source tree.

## Overnight execution

Follow [the overnight plan](docs/team/OVERNIGHT_PLAN.md): keep a continuing baseline, collect corrective data, evaluate immutable exports concurrently and promote measured improvements. Target Sunday 10:30 feature freeze, 11:15 final accepted submission, and the 12:30 cutoff, London time.

Each handoff records code/data/model revisions, verification command, observed result and next action. Source belongs in Git, complete model assets in the team's Hugging Face repository, credentials in provider secret storage, and generated outputs in ignored local/cloud paths.

Created in [T3 Code](https://t3.codes).
