# Devin lightweight QA playbook

**This playbook covers Devin QA assignments.** Vikkash separately authorizes bounded Claude Opus 5.5 implementation tasks via Devin, with core-owner review. Core humans and Codex/Cursor/Antigravity workers own architecture, implementation and all substantive training, generation and evaluation. Heavy jobs run on Modal under core ownership.

Start with two independent QA jobs. Expand to 2–50 sessions only when distinct inexpensive checks are ready. One good report is more useful than many duplicate reports.

## Assign a small, concrete check

Every ticket needs only:

- Input commit and the small files/artifacts to inspect.
- One question or existing command to reproduce.
- A core owner for findings.
- An output report path, such as `runs/qa/QA-01/report.md`.
- A CPU-only timebox, normally **twenty minutes or less**.

Devin may read code, run existing cheap tests and write its assigned report. It does not change implementation, own architecture, train policies, provision GPUs, generate datasets, download large models, deploy, submit or merge. If a check requires those actions, return the precise dependency to the core owner and finish the useful cheap portion.

## Ready job types

| Check | Inputs | Useful finding |
|---|---|---|
| Contract/unit regression | Frozen source and `make check` / existing unit command | Reproduced failure with the actual output and affected interface |
| Manifest/configuration | Existing JSON and official API/runtime snapshot | Wrong entry point, schema, channel order, backend selection or incompatible field |
| Source-file audit | Tracked-file inventory and documented repository limits | Missing required source, unwanted archive/weight/cache, size/count problem |
| Data metadata | Small manifests, split maps and existing audit report | Missing source revision, parent split overlap, contradictory action convention |
| Saved result consistency | Existing summaries and bounded logs | Wrong totals, missing case IDs/revisions, inconsistent completion or latency claims |
| Documentation | Setup instructions, links, commands and role map | Broken link, obsolete command, missing role or conflicting provider assignment |
| Runtime compatibility | Imports, runtime lock files and export inventory | Unsupported package, missing local asset or undeclared path dependency |
| Cheap reproduction | An existing CPU regression command and its expected output | Whether the claimed result reproduces on the same revision |

Do not count a failure to download a model as a model-quality result. Do not report a suspected bug as reproduced without executing the relevant cheap check or providing conclusive source evidence.

## Three check levels

| Level | Owner | What it establishes |
|---|---|---|
| `make check` | Core or Devin QA | Scaffold/source checks and the deliberate hold-backend contract |
| `make model-check WEIGHTS=/absolute/path/export` | Core only | Actual model snapshot loads and acts; the helper rejects hold configuration |
| Official practice / real GPU evaluation | Core only | Exact-runtime compatibility, request budget, model behaviour and task results |

Passing the first level does not establish the second or third. Devin may inspect saved reports from core checks but does not launch them.

## Two core checks remain independent

Before promoting a candidate, the implementation owner verifies the changed code and actual model interface. The evaluation/runtime owner independently verifies the exact export against the runtime and appropriate rollout cases. This is a short evidence handoff, not an extra approval ceremony. QA reports help both owners find problems early.

## Report format

```text
QA ticket / input revision:
Core owner:
Check performed / command:
Exit code and observed output:

Finding:
Severity: BLOCKER | MAJOR | MINOR | INFO
Affected files / artifact IDs:
Expected behaviour:
Exact reproduction or source evidence:
Suggested next investigation:

Passed checks:
Not tested / timebox limit:
```

- **BLOCKER:** a demonstrated failure prevents loading, legal actions, required setup or the intended release.
- **MAJOR:** a demonstrated defect can invalidate data or results or cause a material regression.
- **MINOR:** a bounded defect with a workable path and limited effect.
- **INFO:** a useful observation or unverified suspicion, clearly labelled.

The core owner fixes the issue and reruns the affected check. Close duplicate reports by linking the original finding. Keep the queue moving; do not build an additional issue-management system during the hackathon.

## Two first tickets

**QA-01 — regression reproduction:** run the existing CPU scaffold checks on the supplied revision, identify whether the actual output agrees with the documented status, and report limitations.

**QA-02 — setup consistency:** inspect `TEAM_START.md`, `README.md`, `AGENTS.md`, the manifest and role docs. Check the existing repository URL, command names, linked files and Devin/core boundaries. Report exact inconsistencies without modifying files.
