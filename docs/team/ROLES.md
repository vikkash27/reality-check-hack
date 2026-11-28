# Who owns what

The four humans own outcomes. Core implementation agents use Codex, Cursor or Antigravity. Devin normally provides lightweight QA reports. Claude Opus 5.5 via Devin can also take a specifically assigned build with a human owner. The initial names below are placeholders for the three teammates; assign names at kickoff without changing the scope.

## Human ownership

| Person | Decisions they own | They hand off |
|---|---|---|
| **Vikkash — integration/runtime** | Shared interfaces, runtime image, resource allocation, release candidate and official submission | A reproducible project, job launch paths, release manifest and submitted revisions |
| **Teammate 2 — learning** | FLUX architecture/configuration, training recipe, preprocessing and checkpoint selection candidates | A loadable checkpoint, normalisation/configuration files and measured training report |
| **Teammate 3 — simulation/data** | Dataset quality, command-label conversion, demonstration generation, scenario coverage and augmentation acceptance | Versioned datasets, an alignment audit, provenance and successful recovery examples |
| **Teammate 4 — evaluation** | Seed banks, case definitions, comparison method, failure taxonomy and promotion recommendation | Paired results, rollout evidence, latency/memory measurements and ranked failure causes |

Vikkash coordinates the shared submission cooldown. All four can make implementation decisions in their area. Shared contracts are agreed between the producer and consumer and recorded before dependent work changes.

Kazy owns the first scripted-baseline submission pipeline run. This task assignment stands independently of the three workstream placeholders. Vikkash coordinates the shared cooldown; Kazy reports the submission ID, pinned revisions and outcome.

## Thirteen core capabilities

These are responsibilities to cover, not thirteen mandatory simultaneous sessions. One worker may cover adjacent capabilities; add a core worker when independent ready work warrants it. The lead coordinates the four human owners. All roles below belong to humans or core Codex/Cursor/Antigravity workers, including architecture, training, generation and model experiments.

| ID | Agent role | Human owner | Owned area | Definition of done |
|---|---|---|---|---|
| LEAD | Integration and experiment coordinator | Vikkash | Task board, decisions and shared interfaces | Ready queue, compatible merges, explicit champion/candidate revisions |
| RT-01 | Policy contract | Vikkash | `policy/entrypoint.py`, action packaging, contract tests | Real backend output passes API checks, repeat requests and episode resets |
| RT-02 | Offline package | Vikkash | Packaging tools, release manifests, snapshot audit | Exact candidate loads with all assets local in the judged image |
| RT-03 | Compute and latency | Vikkash | `infra/modal/`, launch/measurement tools | Independent training/eval workers, unique outputs, measured full-request budget |
| ML-01 | FLUX embodiment | Teammate 2 | `policy/backends/flux.py`, model preprocessing | Actual UR checkpoint produces the agreed seven-channel output |
| ML-02 | Trainer and exporter | Teammate 2 | `training/`, training configs | Backward pass, resumable run and export reload work with measured memory/throughput |
| ML-03 | Goal and recovery model | Teammate 2 | Explicit experimental policy/training modules | One controlled goal/recovery hypothesis passes a paired comparison or is rejected |
| DATA-01 | Real-data ingestion | Teammate 3 | Dataset ingestion, action conversion, split manifests | Audited sample episodes and verified command conversion; no source-family leakage |
| DATA-02 | Simulator demonstrations | Teammate 3 | Teacher/generation code and scene configs | Successful trajectories with attempted/accepted counts and recoveries |
| DATA-03 | Coverage and augmentation | Teammate 3 | Coverage reports, native/BFL/Cosmos variants | Traceable training-only variants with geometry/timing checks and measured utility |
| EVAL-01 | Evaluation runner | Teammate 4 | `evaluation/`, seed/case configs | Reproducible quick screen, paired promotion suite and per-episode metrics |
| EVAL-02 | Rerun and diagnosis | Teammate 4 | Review tools and failure reports | Synchronized rollout evidence and a ranked corrective-data queue |
| EVAL-03 | Independent challenger review | Teammate 4 | Review reports; proposed patches in its task folder | Reproduced result, regression analysis and clear promote/retain recommendation |

Assign each worker one writable scope. Test files belong to their implementation owner; shared fixtures belong to RT-01. Changes to `manifest.json`, the backend protocol, shared schema or runtime pins go through the integration workstream with affected owners involved.

## Provider routing and parallelism

| Resource | Assigned work | Boundary |
|---|---|---|
| Four humans | Workstream decisions, integration and interpretation of evidence | Each person remains accountable for their area |
| Codex/Cursor/Antigravity | Architecture, FLUX/training/data/eval implementation, debugging and substantive review | Own bounded code paths and return verified artifacts |
| Modal | Core-operated training, generation, model inference and benchmark jobs | Unique run IDs, immutable inputs, allocated GPU limits |
| Devin QA, 2–50 optional sessions | CPU contract/unit regressions, metadata/manifests, file audits, doc links, existing logs/results and reproduction of cheap checks | Reports only; no architecture, training, GPU provisioning, generation, heavy implementation, deployment, submission or merge |

Start Devin with two useful independent checks and expand when there are more distinct inexpensive checks. The maximum is available capacity, not a target to keep busy. See [QA_PLAYBOOK.md](QA_PLAYBOOK.md).

Use a separate worktree/checkout and task output directory for each core writer. QA reviewers inspect an immutable revision and write only their assigned report. Keep shared datasets/checkpoints read-only. Agents do not share live policy episode state.

The lead may allocate Modal capacity to core workstreams once, then let owners dispatch within it. Reallocate when measured throughput or the next important experiment warrants it. Devin QA capacity does not expand the GPU budget.

## Handoff between workstreams

1. **Data → learning:** dataset revision, split map, action convention, camera mapping and audited examples.
2. **Learning → runtime/evaluation:** checkpoint revision, complete local assets, preprocessing/normalisation and inference settings.
3. **Runtime → evaluation:** code/runtime revision, launch command and limits used.
4. **Evaluation → data/learning:** failed case IDs, first failure phase, evidence and the next testable change.
5. **All → integration:** a compact handoff with verification evidence, using [the template](HANDOFF_TEMPLATE.md).
