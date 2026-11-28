# Join the team workspace

Use `main` in the existing [team repository](https://github.com/vikkash27/reality-check-hack). The team scaffold and verified owner work are integrated. In an existing clean checkout, run:

```sh
git fetch origin
git switch main
git pull --ff-only origin main
make check PYTHON="uv run --python 3.12 python"
```

A fresh clone opens on `main`. For parallel implementation, start an isolated task branch at the current `origin/main` commit and claim its paths on the [task board](docs/team/TASK_BOARD.md). Vikkash integrates and pushes verified milestones to `main`.

## First submission

Kazy owns the scripted baseline from practice through the first submission pipeline run. The current [vision and IK experiment](evaluation/challengers/vision_ik/README.md) is available as a starting point. Its measured policy lifts and holds a bolt. Kazy chooses the baseline revision to submit and records what it actually does. Coordinate the hourly slot with Vikkash. See the [handoff](docs/team/TASK_BOARD.md#first-submission--kazy).

Assign the names in [ROLES.md](docs/team/ROLES.md):

1. **Vikkash:** integration/runtime, compute and submissions.
2. **Teammate 2:** learning and FLUX.
3. **Teammate 3:** simulation/data.
4. **Teammate 4:** evaluation and failure analysis.

Each teammate runs the cheap checks and takes the first ready task in their area. Human owners remain responsible for decisions and interpreting results.

## Start core work and lightweight QA

Give [START_LEAD_PROMPT.md](START_LEAD_PROMPT.md) to the lead. Use [TASK_BOARD.md](docs/team/TASK_BOARD.md) for dependencies and file ownership.

The thirteen core entries are capabilities, not a mandatory thirteen-agent launch. Start Codex/Cursor/Antigravity workers for ready independent tasks. Core writers use separate worktrees or checkouts and distinct output directories. Core owners operate heavy training, generation and evaluation jobs on Modal.

Start **two Devin QA sessions** on independent cheap checks, then expand up to the available 2–50 sessions only when useful separate checks exist. Follow [QA_PLAYBOOK.md](docs/team/QA_PLAYBOOK.md). Devin returns reports; it does not train, provision GPUs, generate data, do heavy implementation, deploy, submit or merge.

## Import the simulator pack where needed

```sh
make pack PACK_ZIP=/absolute/path/reality-check-contestant-pack.zip
```

The importer verifies the archive and puts it under ignored `.local/contestant-pack/`. Follow [PRACTICE_LOCAL.md](docs/PRACTICE_LOCAL.md) for native or image-based practice. Initial source smoke checks need no GPU.

## Run the first four core deliverables concurrently

| Owner | Deliverable |
|---|---|
| Runtime | Actual FLUX load/act path in the pinned runtime; precise blockers |
| Learning | Correct preprocessing and a full backward-pass pilot |
| Data | Audited real episodes, verified command conversion and a valid sim trajectory |
| Evaluation | One public run with saved outcome and failure evidence |

Continue through [the overnight plan](docs/team/OVERNIGHT_PLAN.md). Keep a continuing baseline and parallel core experiments. Use QA to catch cheap regressions quickly while core workers improve the robot policy.
