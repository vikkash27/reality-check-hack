# Scaffold verification — 28 November 2026

## Integrated branch evidence

- Hugging Face authenticated a team credential and authorised a request for the pinned FLUX.3 Action base file `flux-3-action-base.safetensors` at revision `d540a6a8034004c43eb81758d2ca6ab645882126`. The file response supplied a download redirect and a size of 13,972,274,512 bytes. This check read metadata only. The base weights, VAE and text encoder still need staging and a measured GPU pilot.

- The official arm64 v13 image ran the VisionIK controller for 1,200 steps on each public task at seed 0. The scorer recorded 0/2 completions, 0.00 mean points, 163 delivered calls, zero clamps and zero safety notices. On the tray task the gripper rose about 17 cm from step 90 to step 180 and held position. The controller has no placement phase. Source `9e4192158ff564f372e09e57379057ffc400d86c`, subtree `evaluation/challengers/vision_ik`, staged commit `fedef754dcc05266f8dd831e7d2077585fdc3f50`, pack `f864e36a1fd1d948222db176a43043a7e3b8db03`. The official scorer finished before a concurrent edit to the shell launcher disturbed its final log capture. We recovered the original report from the outer stdout capture, checked its staged commit and both full episodes, and reran the committed launcher successfully on both tasks with a 16-step cap. [Full scorer output](../evaluation/evidence/vision_ik_seed0/report.json)

- The scaffold archive SHA-256 is `67a1fa27b4d8638b7d464ad52cb98a9c90d51e08376e76029c01ed4d132209a3`. All four downloaded copies matched. The 16 competition references matched the official participant archive byte for byte. GitHub Actions passed on scaffold commit `5ce09465`.
- Two independent CPU QA tickets covered the fixed scaffold revision. The Python 3.12 hold self-test ended in ALL PASS (13 passed, the optional FastAPI example skipped); 27 unit tests passed. A packaging-document path from the second review was corrected in `b22b03d1`.
- At `b22b03d1` the arm64 v13 policy image completed three warmup calls and one 16-step repetition per public task at seed 0. The hold scored zero on both, with zero clamped or malformed steps. Full-request p50 was 2.7 ms and p95 was 3.0 ms across two calls; the launcher could not read peak memory. See [local practice](PRACTICE_LOCAL.md#docker-desktop-on-apple-silicon) for reproduction.
- Two native starter smokes reproduced the same applied commands and physical-state hashes over 16 steps on both public tasks at seed 0. Separate native and official-image evidence is retained for the evaluation owner.

- The official arm64 Docker runner at `933bb635` completed the full seed-0 bolt-to-tray episode on an M4 Pro. Hold used 75 requests for 1,200 steps, scored 0 and accumulated 0.173 s in delivered calls. No clamps or holds were reported. Peak memory was unavailable.
- The privileged simulator teacher placed the bolt at generation seed 10002 in 299 steps, scoring 95.048. Independent rendered replay matched every state hash and all saved current/goal JPEGs. This is demonstration-generation evidence. [Teacher record](../data_pipeline/sim/evidence/bolt_to_tray_s10002_r2.json)
- DATA-01 replayed 73 real episode sequences through the public engine. Across 42 unflagged episodes the commanded target tracked the reconstructed absolute trajectory to within 3e-10 rad. The original real-cell commands remain unknown. [Replay report](../data_pipeline/reports/data01/sim_replay.json)
- The offline visual loader read the lineage-grouped DATA-01 labels and real videos. The inspected batch held one instruction, a seven-value state, 16 seven-channel actions and 17 RGB frames per camera. All three camera tensors had shape `(1,17,3,360,640)`. [Window evidence](../data_pipeline/reports/data01/visual_window.json)

## Historical archive verification

The user supplied the existing repository URL and restricted Devin to lightweight QA. The current handoff preserves that repository; core Codex/Cursor/Antigravity workers own implementation and GPU jobs. Devin reviews small artifacts and runs cheap checks only.

The subsequent review fixed:

- Untracked source escaping preflight and ignored local files entering smoke staging.
- A misleading generated smoke fixture after the manifest entry point changed.
- Simulator changes escaping the importer's limited reference-hash check; every original file is now checked.
- Invalid/nonfinite practice budgets and dirty-source launches.
- Silent policy-side clipping, incomplete direct-call envelopes and smoke-config overwrite handling.

Added an actual-model gate: `make model-check WEIGHTS=...` rejects hold configurations before attempting the supplied model. This gate does not establish GPU runtime or task performance.

**Archive-builder verification:** `make check` passed with the real TeamPolicy smoke path, official self-test **16 passed / 0 skipped / ALL PASS**, and **27 unit tests passed**. Source preflight, JSON parsing and current documentation links passed. A hold snapshot was explicitly refused by the actual-model gate. Full imported-pack integrity was rechecked successfully.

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

## Outstanding when the original archive was prepared

- Real FLUX inference, adaptation, training or export.
- Dataset download, actual contents audit or target-conversion replay.
- Full simulator rollout or task-score measurement.
- GPU throughput, real-arm performance or offline judged-image execution.
- Hosted GitHub Actions execution.
- Remote repository changes, collaborator invitations, paid compute or official submission. The user has already created `vikkash27/reality-check-hack`.

Docker is unavailable here; the practice environment has not been installed. The GitHub CLI has no authenticated host. Unauthenticated Git/HTTP attempts could not read the existing repository, so no remote contents or changes are claimed. The source archive is ready to integrate into the existing repository using TEAM_START.md.

Update this document when new validation actually runs. Preserve the distinction between local contract checks, a trained-model check and closed-loop task performance.
