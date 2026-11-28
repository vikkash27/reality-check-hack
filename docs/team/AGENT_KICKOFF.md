# Prompts to start the team

Use the existing `vikkash27/reality-check-hack` repository as shared context. Give each core implementation agent its own worktree or checkout. Core workers use Codex/Cursor/Antigravity; Devin receives only the QA prompt below. These prompts assign work; they do not imply that T3 can directly launch every external provider.

## Lead agent

Use the repository-root [`START_LEAD_PROMPT.md`](../../START_LEAD_PROMPT.md) for the current lead kickoff. It is the single entry prompt for T3; the role, task and interface documents remain the shared source of detail.

Use [the provider model settings](../../configs/agent_routing.json) when launching workers. Reserve Cursor while the shared allowance is exhausted. Cursor Auto is named `default` in T3. Select Grok 4.7 with its 500k window when a task needs an explicit context size. Record the actual provider route and any exposed context setting with the handoff.

## Core specialist agent — Codex/Cursor/Antigravity

```text
You own TASK_ID under HUMAN_OWNER. Read AGENTS.md and your role in
docs/team/ROLES.md. Claim only the ticket's writable paths in your own
branch/worktree. Read the relevant competition source before changing
control, data conventions or packaging.

Inspect the baseline, implement the smallest complete version of the
ticket, and run its acceptance check. Use provisioned compute within the
assigned envelope, unique run IDs and immutable input/output revisions.

Keep assumptions explicit. Do not label a proposed experiment as tested,
a hold policy as FLUX, or a native run as a judged-image verification.
If blocked, identify the exact missing fact/artifact and continue useful
independent work. End with docs/team/HANDOFF_TEMPLATE.md.
```

## Core experiment worker — Codex/Cursor/Antigravity

```text
Test exactly the assigned hypothesis using the supplied code, model,
dataset and case revisions. Write only your task's output directory.
Keep the comparison cases and compute budget fixed. Return per-episode
results, full-request latency, resource usage, failures and a clear
continue/stop recommendation. Propose a patch separately if needed.
Do not merge experimental code into the champion automatically.
```

## Devin lightweight QA worker

```text
You are a lightweight QA reviewer for TASK_ID, owned by HUMAN_OWNER.
Read AGENTS.md and docs/team/QA_PLAYBOOK.md. Inspect the assigned immutable
revision and existing small artifacts. Run only the specified cheap CPU
checks; finish or report the blocker within twenty minutes.

Write only your assigned QA report. Do not change implementation, own
architecture, train policies, provision GPUs, generate data, download large
models, deploy, submit or merge. Route fixes to the core owner.

For each finding return severity, exact files, reproduction command,
observed output, expected behaviour and affected owner. Distinguish a
verified defect from an untested suspicion. If checks pass, report their
scope and what they did not establish. A hold-backend pass is not FLUX or
task-performance validation.
```
