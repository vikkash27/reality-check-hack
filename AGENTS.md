# Team instructions for coding agents

## Mission and current status

We are four humans building a competitive FLUX.3 Action policy for Reality Check on 28–29 November 2026. Work continues overnight. The shared repository is [vikkash27/reality-check-hack](https://github.com/vikkash27/reality-check-hack). Use `main` as the shared integration branch. Start isolated worker tasks from its current commit and push verified milestones regularly. Kazy owns the first scripted-baseline submission pipeline run; Vikkash coordinates the shared hourly slot.

Core humans and Codex/Cursor/Antigravity agents own implementation, architecture, training, data generation and evaluation. **Devin normally handles lightweight QA. Vikkash also authorizes Claude Opus 5.5 via Devin for bounded implementation with a named owner and owned files.** Heavy jobs run on Modal under core ownership.

This repository is the shared submission scaffold. The explicit `hold` backend is a contract smoke test. The `flux` backend must fail clearly until its real implementation is complete. Passing the scaffold checks does not establish manipulation performance. Never replace a failed FLUX load with a hold policy silently.

## Read first

1. `README.md` for setup and the latest verified status.
2. `docs/team/ROLES.md` for your human owner and file boundaries.
3. `docs/team/TASK_BOARD.md` for ready work and dependencies.
4. `docs/ARCHITECTURE.md` and `docs/DATA_CONTRACT.md` for shared interfaces.
5. `docs/competition/docs/api.md` in full and the limits in `docs/competition/contestants/RULES.md` before changing control code.
6. `docs/competition/contestants/SUBMIT.md` and `docs/competition/contestants/KNOWN-ISSUES.md` before changing packaging.
7. `docs/team/OVERNIGHT_PLAN.md` for milestones and promotion gates.

The uploaded participant pack in `docs/competition/` is the current source of competition facts. `configs/participant_pack.json` records its identity. Earlier research in `planning/` provides hypotheses; current team documents and the uploaded pack override superseded research assumptions. Record new organiser changes with their source and affected checks.

## Four human owners

| Owner | Accountable for | Primary paths |
|---|---|---|
| Vikkash Sureshkumar | Integration, runtime, compute allocation and official submissions | `manifest.json`, `policy/entrypoint.py`, `policy/actions.py`, `infra/`, `tools/`, shared scripts and build files |
| Teammate 2 — learning | FLUX adaptation, training, checkpoint export and goal/recovery modelling | `policy/backends/flux.py`, model-specific policy code, `training/`, training configs |
| Teammate 3 — simulation/data | Demonstrations, action conversion, synthetic data and coverage | `data_pipeline/`, data configs and manifests |
| Teammate 4 — evaluation | Paired benchmarks, Rerun review and promotion evidence | `evaluation/`, evaluation configs and result summaries |

Replace teammate labels with names once agreed. Keep responsibilities stable when changing names. The role map covers twelve specialist capabilities plus a lead; it is not a requirement to launch thirteen simultaneous threads. Assign core workers to ready tasks as needed. See `docs/team/ROLES.md`.

## Work autonomously within a bounded task

- Inspect existing code and run the relevant baseline before editing. Use one branch/worktree per implementation task, named `runtime/<task>`, `learning/<task>`, `data/<task>` or `eval/<task>`.
- State the task ID, input commit, owned paths, expected artifact and acceptance command before starting. Read across the repository; write only assigned paths.
- Owners may merge changes to their area after the applicable checks. Coordinate a shared-interface change with the integration owner and its consumers; keep unrelated work moving.
- Investigate answerable questions using source and experiments. Report an inaccessible dependency precisely, choose a reversible working assumption where appropriate, and continue independent work.
- Use Codex/Cursor/Antigravity for core development. Launch parallel core workers when ready tasks have independent scopes. Each job must produce evidence or an artifact.
- Use Devin only for cheap contract/unit regressions, file/manifest/metadata audits, existing log/result checks, documentation links, dependency compatibility inspection and reproduction of existing cheap checks. Follow `docs/team/QA_PLAYBOOK.md`; ordinary QA jobs are CPU-only and bounded to twenty minutes.
- Devin returns findings with severity, affected files, exact reproduction and observed output. Core owners implement fixes. The QA lane does not own architecture, training, provisioning, datasets, implementation, deployment, submissions or merges. Opus building tasks use the core code-review and testing gates.
- Core workers run Modal GPU jobs within the workstream's allocated resource envelope. Give each job a unique ID and output location. The lead maintains the shared allocation so jobs do not overwrite artifacts or compete unexpectedly. Routine core jobs within that allocation do not need repeated permission.
- Save checkpoints and data as immutable revisions. Keep large files, caches, credentials and weights out of Git. Log code/data/model/runtime revisions with every measured result.
- End with the handoff in `docs/team/HANDOFF_TEMPLATE.md`. Clearly distinguish implemented, tested, proposed and blocked work.

## Shared technical boundaries

- Entry point: `policy.entrypoint:TeamPolicy`; schema 3, contract `v0`.
- Backend output: 1–16 rows of seven finite values: six **commanded-target increments in radians** plus an **absolute gripper opening** in `[0, 1]`. The wrapper packages the event action.
- Input: instruction, three current and three goal camera views, and proprioception. Preserve camera order and timestamp alignment.
- Dataset correction: `w3joe/reality-check-dataset`, revision `v3.0`, contains absolute next joint-position targets. They are not ready-made event increments. Follow `docs/DATA_CONTRACT.md` and verify the conversion before long training.
- Runtime: load all models from `/weights`; write only to `/scratch`; no network or dependency installation during judging. Local development overrides must be explicit.
- Preserve the organiser's SDK and self-test. Judging supplies its own SDK/runtime. Do not shadow installed packages.
- Current pack documents a 90-second cumulative `/act` budget. The team's conservative local gate is 60 seconds pending an authoritative dashboard update.

## Verification and release

Use `make check` for the local scaffold checks. For real model changes, run the official self-test with that actual snapshot and require `ALL PASS`; `CONTRACT ONLY` is insufficient. GPU inference, training and public-task rollouts need their own measured results.

QA reports inform two core-owned checks: the changed code/interface is correct, and the exact candidate works in its intended runtime and closed-loop evaluation. A batch of passing Devin reports does not replace either check.

Maintain a deployable champion while evaluating challengers on the same seeds. Prioritise completion and recovery, then precision and speed. Vikkash coordinates the shared hourly official-submission slot. Sunday targets: 09:00 comparison, 10:30 feature freeze, 11:15 accepted final candidate, 12:30 deadline, all London time.
