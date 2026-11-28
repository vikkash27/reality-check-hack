# Scaffold verification — 28 November 2026

## Latest setup review

The user supplied the existing repository URL and restricted Devin to lightweight QA. The current handoff preserves that repository; core Codex/Cursor/Antigravity workers own implementation and GPU jobs. Devin reviews small artifacts and runs cheap checks only.

The subsequent review fixed:

- Untracked source escaping preflight and ignored local files entering smoke staging.
- A misleading generated smoke fixture after the manifest entry point changed.
- Simulator changes escaping the importer's limited reference-hash check; every original file is now checked.
- Invalid/nonfinite practice budgets and dirty-source launches.
- Silent policy-side clipping, incomplete direct-call envelopes and smoke-config overwrite handling.

Added an actual-model gate: `make model-check WEIGHTS=...` rejects hold configurations before attempting the supplied model. This gate does not establish GPU runtime or task performance.

**Current verification:** `make check` passed with the real TeamPolicy smoke path, official self-test **16 passed / 0 skipped / ALL PASS**, and **27 unit tests passed**. Source preflight, JSON parsing and current documentation links passed. A hold snapshot was explicitly refused by the actual-model gate. Full imported-pack integrity was rechecked successfully.

The earlier clean-standard-library check below records the initial scaffold revision; it is not a second current GPU/model validation.

## Completed

- Read the supplied pack's API and rules; preserved organiser SDK, self-test and sample observations.
- Ran the original starter before changes: contract checks passed, original example load/act skipped because its optional model dependencies were absent.
- Ran `make check` on Python 3.12.14: official self-test **16 passed, no skips, ALL PASS**; **13 unit tests passed**; source preflight passed.
- Repeated integration in a clean standard-library-only environment: official self-test **13 passed, one optional FastAPI example skipped, ALL PASS**; **13 unit tests passed**. The actual TeamPolicy load/act path ran and returned a valid 16-action chunk.
- Verified that `CONTRACT ONLY` with exit code zero is rejected by the team check wrapper.
- Imported the actual participant ZIP with its SHA-256, provenance and reference hashes verified; idempotent reimport succeeded.
- Verified practice CLI argument construction against the supplied launcher. Image launcher uses `--policy-ready-timeout 1800`; native runner uses `--ready-timeout 1800`.
- Checked current local documentation links and JSON parsing.

All policy smoke checks used the explicitly configured **hold backend**, which has no manipulation capability. These are local scaffold checks.

## Not completed in this environment

- Real FLUX inference, adaptation, training or export.
- Dataset download, actual contents audit or target-conversion replay.
- Full simulator rollout or task-score measurement.
- GPU throughput, real-arm performance or offline judged-image execution.
- Hosted GitHub Actions execution.
- Remote repository changes, collaborator invitations, paid compute or official submission. The user has already created `vikkash27/reality-check-hack`.

Docker is unavailable here; the practice environment has not been installed. The GitHub CLI has no authenticated host. Unauthenticated Git/HTTP attempts could not read the existing repository, so no remote contents or changes are claimed. The source archive is ready to integrate into the existing repository using TEAM_START.md.

Update this document when new validation actually runs. Preserve the distinction between local contract checks, a trained-model check and closed-loop task performance.
