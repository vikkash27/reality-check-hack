# Current task board

This is the actionable ownership map for this repository. The machine-readable catalogue in `planning/agent_tasks.json` uses these same current roles and paths. Mark results only after the relevant command or artifact exists.

Status values: `READY`, `WAITING`, `ACTIVE`, `VERIFY`, `DONE`, `BLOCKED`. A scaffold file's existence does not complete its corresponding model/training task.

## Run 88 and the FLUX release decision

Vikkash submitted Run 88 at 15:59 London on 28 November. It scored 14.52, with 76.19 on bolt-to-tray, 39.99 on the two-part fixture and zero on each of four hidden tasks. The team chose to wait for a qualified FLUX candidate for the next eligible slot at 16:59. Vikkash coordinates release. Kazy owns the scripted baseline.

| Workstream | Measured result | Release implication |
|---|---|---|
| Evaluation, scripted controller | Completed 49 of 64 local public-task episodes against Run 88’s 38. Both completed 5 of 8 in the pinned AMD64 runtime panel. | Keep as a paired control. |
| Learning, frozen FLUX with trained command retrieval | Placed 2 of 2 training bolts, missed contact on all 3 independent layouts. | Keep in development. |
| Evaluation, size-aware grasp | Fresh M24 pocket placements improved from 0/8 to 3/8. M36 fell from 5/8 to 4/8. | Keep as an exploratory change. |
| Data | 100 independent simulation layouts yielded 50 successful parents and 3,811 verified windows. | Split by parent layout for learning and validation. |

The learning owner and evaluation owner must demonstrate that FLUX improves held-out placements under matched resets and meets runtime and safety checks before Vikkash uses the slot. The hidden tasks are assessed by the organiser. [Run 88 and paired evidence](../../evaluation/evidence/run88-handoff/README.md) · [FLUX film and measurements](../../training/evidence/fastener-phase-ace7ebde2ec9/README.md) · [Nut placements](../../evaluation/challengers/nut_pose_scale/README.md)

## First submission — Kazy

**Accepted at 13:23 London on 28 November.** Kazy submitted [Dexterous run #33](https://aiengine.exchange/sessions/045d4495-f69a-4c4a-bd6c-91b3394e84c3/policy/33) using the public team repository. The dashboard confirmed both revisions below. The next hourly slot is around **14:23 London**. Vikkash coordinates the shared cooldown.

**Release available.** Kazy merged the placement controller and calibration exporter in `83680c22`. Vikkash independently verified the exported files against the [team release commit](https://github.com/vikkash27/reality-check-hack/tree/4437ceb9dcab7be8e8e52ee15bed89dd37d857a3) and the calibration payload against the [public HF revision](https://huggingface.co/Kazybek/dexterous-visionik-v1/tree/ab823f483316f619f091c7a2201249b8ef1f5127). The ARM64 v13 self-test passed all ten checks. Full public bolt-to-tray practice solved seeds 0 and 2 for 99.34 and 99.67 points using the byte-identical export. The published code solved an additional seed 4 for 101.82 points in 187 steps. All three obtained full precision with zero clamps. Seeds 0 and 2 informed development. Washer and fixture instructions still hold. [Seeds 0 and 2](../../evaluation/evidence/kazy_visionik/seeds_0_2.json) · [Seed 4](../../evaluation/evidence/kazy_visionik/seed_4.json)

**Priority 1: scripted baseline.** Kazy selects the scripted policy, verifies its root manifest and entry point, runs the official self-test and public practice on the exact candidate, and takes that revision through the submission pipeline. Vikkash coordinates the team cooldown and release visibility. Teammate 4 captures case-level results. FLUX training can progress independently of this submission.

The release is now in the **public team repository**, branch `runtime/visionik-v1`, at the same verified code SHA. Run #33 used these values.

| Form field | Value |
|---|---|
| GitHub repository | [https://github.com/vikkash27/reality-check-hack](https://github.com/vikkash27/reality-check-hack) |
| Code revision | `4437ceb9dcab7be8e8e52ee15bed89dd37d857a3` |
| Hugging Face model repository | [https://huggingface.co/Kazybek/dexterous-visionik-v1](https://huggingface.co/Kazybek/dexterous-visionik-v1) |
| Model revision | `ab823f483316f619f091c7a2201249b8ef1f5127` |

The pinned release root selects `challenger:VisionIK`; `main` still selects `policy.entrypoint:TeamPolicy`, so keep the code revision above. An anonymous team-repo clone and fresh pinned-HF self-test passed all ten checks. The policy loads numeric calibration from `/weights`; it is a scripted camera/IK controller, not a learned VLA. Hidden tasks and real goal-photo geometry are untested.

The [Modal pinned amd64 v13 gate](https://modal.com/apps/kazybekkh/main/ap-ozSmQrm4dWnDDDYN25EU0L) passed on RTX PRO 6000: 20 release hashes, `rc_runtime` selfcheck and actual HTTP/duplicate/malformed-request checks, UID 10001, external networking blocked. Seeds 0 and 2 both succeeded in 222/225 steps for 99.344028/99.150375 points (mean 99.247202); each used under 0.3 seconds of the runner's 90-second act budget. This was a shared-sandbox practice check, not full organiser Docker isolation or an official submission.

**Official result, 13:40 London.** Run #33 scored **6.40 overall**. On the tray task, repetitions 1 and 2 succeeded at 100% placement precision (100.15 and 100.92 points). Repetitions 3 and 4 missed, yielding a task mean of **50.27**. The fixture task scored 0.00. The four hidden task scores were 0.00, 0.62, 0.00 and 0.00, each weighted 1.5 times a public task. All repetitions ended normally. [Official submission guide](../competition/contestants/SUBMIT.md)

## Core work

V1 has completed multi-window training, immutable export, official offline model checks and a paired full GPU rollout. Both the initial projection and V1 scored zero on the bolt episode. V2 improved label fit across all three panels but missed the stationary-control gate. Teammate 2 owns the next visual adapter fit. Teammate 3 owns new demonstration parents and Teammate 4 owns the paired performance test. [Run 33 and FLUX evidence](RUN_33_ANALYSIS.md#next-model-decision)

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

Teammate 4 owns the failure labels and review queue. The local [review packet](../../evaluation/encord_review/README.md) contains exact simulator steps, synchronized clips and label fields. Encord documents Merlin via MCP. Confirm the sponsor workspace and available connector before importing the clips. Teammate 3 carries reviewed labels back to the source episode and split. Keep the project identifier, clip IDs and label export revision with the review evidence.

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

## Shared experiment tracking

The live board is [Reality Check Robotics Hackathon](https://linear.app/dexterous-reality-check/project/reality-check-robotics-hackathon-46b384385f9a), team `DEX`. Select the `dexterous-linear` Codex connection on Vikkash’s Mac. Agents should read their issue and current owner before starting, record the result on that issue and link the exact evidence. The [tester is done](https://linear.app/dexterous-reality-check/issue/DEX-8), the [eight-case baseline comparison is complete](https://linear.app/dexterous-reality-check/issue/DEX-9), and the [FLUX recovery experiment is queued](https://linear.app/dexterous-reality-check/issue/DEX-10). The separate [Isaac capacity pilot](https://linear.app/dexterous-reality-check/issue/DEX-14) measures whether GPU-vectorized scenes can augment data collection. The team’s existing washer review and fixture work remain on [DEX-5](https://linear.app/dexterous-reality-check/issue/DEX-5) and [DEX-6](https://linear.app/dexterous-reality-check/issue/DEX-6). Teammate 4 owns the Rerun evidence for a candidate. Link the policy commit, model snapshot digest, paired task/seed/room, official or local score, and first failed control step on the corresponding issue. Kazy and Vikkash use the paired result when selecting the next submission. [Rerun viewer and journal commands](../../evaluation/README.md) · [Planner comparison](../../evaluation/PLANNER_BENCH.md)
