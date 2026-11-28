# Current task board

This is the actionable ownership map for this repository. The machine-readable catalogue in `planning/agent_tasks.json` uses these same current roles and paths. Mark results only after the relevant command or artifact exists.

Status values: `READY`, `WAITING`, `ACTIVE`, `VERIFY`, `DONE`, `BLOCKED`. A scaffold file's existence does not complete its corresponding model/training task.

## First submission — Kazy

**Release available.** Kazy merged the placement controller and calibration exporter in `83680c22`. Vikkash independently verified the exported files against the [standalone GitHub commit](https://github.com/Kazybekkh/dexterous-visionik/tree/4437ceb9dcab7be8e8e52ee15bed89dd37d857a3) and the calibration payload against the [public HF revision](https://huggingface.co/Kazybek/dexterous-visionik-v1/tree/ab823f483316f619f091c7a2201249b8ef1f5127). The ARM64 v13 self-test passed all ten checks. Full public bolt-to-tray practice solved seeds 0 and 2 for 99.34 and 99.67 points using the byte-identical export. The published code solved an additional seed 4 for 101.82 points in 187 steps. All three obtained full precision with zero clamps. Seeds 0 and 2 informed development. Washer and fixture instructions still hold. Official submission remains with Kazy. [Seeds 0 and 2](../../evaluation/evidence/kazy_visionik/seeds_0_2.json) · [Seed 4](../../evaluation/evidence/kazy_visionik/seed_4.json)

**Priority 1: scripted baseline.** Kazy selects the scripted policy, verifies its root manifest and entry point, runs the official self-test and public practice on the exact candidate, and takes that revision through the submission pipeline. Vikkash coordinates the team cooldown and release visibility. Teammate 4 captures case-level results. FLUX training can progress independently of this submission.

The earlier grasp-only camera/IK prototype completed zero placements across three capped native episodes and lifted one bolt. Its package manifest selects `challenger:VisionIK` when the challenger directory is exported as the policy root. The repository root manifest still selects `TeamPolicy`. Kazy must verify the actual submission entry point with the chosen code snapshot.

Kazy can reproduce the camera/IK packaging check below from the team checkout. At `c19452efecee822d84b6e32a4c5d4dbef91060e7`, the official arm64 v13 image loaded the four exported files offline and returned six valid actions on the supplied step-zero observation. All ten self-test checks passed. The scripts directory is mounted as test tooling. Judged amd64 practice and dashboard acceptance of a public model snapshot for this weight-free controller are still unverified.

```sh
stage=$(mktemp -d)
mkdir -p "$stage/code" "$stage/weights"
git archive c19452efecee822d84b6e32a4c5d4dbef91060e7:evaluation/challengers/vision_ik \
  manifest.json challenger.py kinematics.py vision.py | tar -x -C "$stage/code"
git archive c19452efecee822d84b6e32a4c5d4dbef91060e7 scripts | tar -x -C "$stage/code"
docker run --rm --platform linux/arm64 --network none --entrypoint python \
  -e PYTHONDONTWRITEBYTECODE=1 -v "$stage/code:/submission:ro" -v "$stage/weights:/weights:ro" \
  ghcr.io/lucasucal/rc-policy@sha256:44c732f59be0be553e9ed6a1b2094f01d6065a0394280f4b6038f02816a40375 \
  /submission/scripts/selftest.py --weights /weights
```

The official practice launcher's shared checks rejected an empty local snapshot (`snapshot_empty`) and accepted a README describing the weight-free controller as the sole snapshot file. Vikkash can repeat the [local camera and scripted policy tests](../PRACTICE_LOCAL.md#docker-desktop-on-apple-silicon) while Kazy prepares the release.

The dashboard requires a **public GitHub code repo** and a **team-owned public, ungated Hugging Face model repo**, including for this pipeline exercise. The shared development repository was private at the last check. Pin both revisions and record the acceptance timestamp, run ID, outcome and earliest next submission here. First submission status: awaiting Kazy's run. [Official submission guide](../competition/contestants/SUBMIT.md)

## Core work

The learning owner completed the first actual FLUX GPU update on a real three-camera training transition. The output projection survived save/reload, and the model produced a seven-channel prediction on the pinned amd64 runtime. Multi-window adaptation, a complete export, and public rollouts are the next learning milestones. [Measured GPU run](../../infra/modal/evidence/ur12e-20261128T132210Z-f05f3d1f/report.json)

The four humans and Codex/Cursor/Antigravity workers own these capabilities. Start the ready work, with one writer per owned scope; the thirteen rows do not require thirteen live threads. Core owners operate heavy jobs on Modal.

| Task | Owner | Initial status | Deliverable | Acceptance / dependency |
|---|---|---|---|---|
| LEAD | Vikkash | ACTIVE | Named owners, shared interfaces, ready queue and run naming | `make check`; every active task has a writable scope |
| RT-01 | Vikkash | ACTIVE | Verified wrapper and real backend contract | Smoke plus real-model self-test; duplicate request/reset checks |
| RT-02 | Vikkash | ACTIVE | Offline snapshot inventory and exact-image launch | Clean load in v13 after ML-01 produces a working model |
| RT-03 | Vikkash | ACTIVE | Modal training/evaluation/data launch paths | Independent workers, unique outputs, resume and resource report |
| ML-01 | Teammate 2 | ACTIVE | Real FLUX backend and seven-channel UR output | Loads local model, handles six views, legal actions; measured latency |
| ML-02 | Teammate 2 | ACTIVE | Trainer, resume and export pipeline | DATA-01 audited batch; backward pass; exported model reloads via ML-01 |
| ML-03 | Teammate 2 | WAITING | Goal/recovery challenger | Baseline plus failure evidence; controlled paired gain or rejection |
| DATA-01 | Teammate 3 | ACTIVE | Dataset audit and verified absolute-target conversion | Check success/failure mix, timestamps, camera order, command replay and grouped splits |
| DATA-02 | Teammate 3 | ACTIVE | Simulator teacher and successful trajectories | Official public task success; save original commanded actions and outcomes |
| DATA-03 | Teammate 3 | WAITING | Coverage report and bounded augmentation | Accepted source trajectories; inherit parent split; validate labels and geometry |
| EVAL-01 | Teammate 4 | ACTIVE | Public evaluation loop and fixed seed banks | One complete recorded run, then 8-case quick screen and paired comparison |
| EVAL-02 | Teammate 4 | WAITING | Rerun timeline and failure atlas | First rollout; synchronized images/state/commands and first failure timestamp |
| EVAL-03 | Teammate 4 | WAITING | Independent candidate review | Candidate artifact plus repeatable result; deployment/gain assessment |

### First active assignments

| Human owner | Current work | First handoff |
|---|---|---|
| Vikkash | RT-01/02 official offline image practice; RT-03 separate Modal pilot | Measured hold runtime, then a validated FLUX export and runtime record |
| Teammate 2 | ML-01 FLUX UR adapter; ML-02 visual training windows | Load/act on actual weights, one backward pass and immutable export |
| Teammate 3 | DATA-01 real label replay; DATA-02 recorded simulator attempt | Pinned audit, usable windows and an engine-scored demonstration |
| Teammate 4 | EVAL-01 fixed-bank comparison; standalone camera + IK challenger | Paired report and first failed or successful placement with its evidence |

The evaluation comparator is available via `python3 -m evaluation.compare --help`. A hold run has exercised both public tasks. Candidate promotion awaits a working model and complete matching seed banks. See the [teammate plan comparison](OVERNIGHT_PLAN.md#saturday-comparison-with-the-teammate-plan) for the scripted fallback, latency and training experiments.

### Encord review handoff

Teammate 4 owns the failure labels and review queue. When labelled rollout clips are ready, use Encord's Mervin CLI to operate the review workflow. Teammate 3 carries reviewed labels back to the source episode and split. Keep the project identifier, clip IDs and label export revision with the review evidence.

## Additional core experiments after the first pipeline works

| Job family | Split work by | Required result |
|---|---|---|
| Evaluation | Candidate × disjoint case shard | Per-episode results with identical comparison cases |
| Dataset audit | Episode subset × failure/quality label | Traceable accepted/rejected segments and reasons |
| Recovery generation | Missed grasp, slip, orientation, placement offset | Successful corrective trajectories and attempted/accepted counts |
| Visual coverage | Room, lighting, size, fixture/camera range | Coverage counts and difficult-case outcomes |
| Latency | Decode, preprocessing, inference, serialization, chunk size | Whole-request profile and a measured candidate improvement |
| Model variants | One resolution, data mixture or goal treatment | Fixed-budget comparison with explicit hypothesis |
| Packaging | Asset inventory, offline load, architecture, model revision | Reproduction command and actionable mismatch report |
| World-model experiment | BFL edit, Cosmos transfer or progress critic | Validity audit and a bounded usefulness comparison |

Assign these to core owners and their Codex/Cursor/Antigravity workers. The lead records the Modal allocation and concurrency. Do not launch duplicate evaluations of the same revision/cases unless the purpose is reproduction. Devin does not run these heavy experiments or own their implementation.

## Optional Devin QA queue

Start with two independent checks; expand to 2–50 sessions when there are distinct cheap tasks. Every job is CPU-only, normally at most twenty minutes, and returns a report rather than changing implementation.

| QA family | Existing inputs | Report required |
|---|---|---|
| Contract/regression | Frozen code revision and existing test command | Command, exit code, actual output and regressions |
| Manifest/configuration | Existing JSON, API snapshot and runtime metadata | Exact field/path mismatch and affected scope |
| Source payload | Tracked-file inventory and documented limits | Unexpected artifacts, missing required files, size/count issues |
| Data metadata | Existing small manifests and audit summaries | Split/provenance/convention inconsistencies; no data generation |
| Result/log consistency | Saved summaries and small logs | Incorrect aggregation, missing revisions or unsupported success claims |
| Documentation | Current setup, roles, links and available commands | Broken links, stale commands, conflicting ownership |
| Runtime compatibility | Imports, installed-package locks and export inventory | Dependency/path mismatch; no model download or GPU load |

Use [QA_PLAYBOOK.md](QA_PLAYBOOK.md) for scope and reporting. Core owners decide and implement fixes, then rerun affected checks.

## Candidate ledger

Record actual candidates below as they appear. Keep data/model/code revisions separate.

| Candidate | Code revision | Data revision | Weights revision | Cases | Completion / score | Request budget | Decision |
|---|---|---|---|---|---|---|---|
| Kazy VisionIK v1 | [4437ceb](https://github.com/vikkash27/reality-check-hack/tree/runtime/visionik-v1) | Scripted | `ab823f4` calibration | Public bolt seeds 0, 2, 4 | 3/3, scores 99.34 / 99.67 / 101.82 | Seed 4 used 0.177 s total act time | Kazy owns first submission |

## Updating this board

The lead edits task status and ownership. Individual agents return their handoff instead of concurrently rewriting this file. Owners can add a task when a new failure or organiser update creates useful work; state which prior result it depends on.
