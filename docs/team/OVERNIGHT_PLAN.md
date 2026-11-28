# Overnight execution plan

We intend to work through Saturday night. Use that time for continuous training, fresh data, parallel evaluation and targeted improvements. The four human owners and Codex/Cursor/Antigravity workers run the substantive work; core-operated heavy jobs run on Modal. Devin supports cheap QA only. All times are London time on 28–29 November 2026. Shift early milestones to the actual start; preserve Sunday's release window.

## Milestones

| When | Runtime/integration | Learning | Simulation/data | Evaluation |
|---|---|---|---|---|
| First 30 minutes | Share repo, assign owners, pass local smoke | Inspect official FLUX route and existing assets | Pin dataset and inspect real episode fields | Import pack and prepare fixed public seeds |
| First 90 minutes | Actual FLUX load/act attempt in v13; collect precise blockers | First audited training batch and full backward-pass pilot | Demonstrate correct action conversion and one valid sim trajectory | One end-to-end public episode with saved outcome |
| Saturday afternoon | Submit a valid useful baseline when ready | Continuing baseline run; export immutable checkpoints | Start coverage-balanced generation | Evaluate exports; identify dominant failure family |
| Before 19:00 venue close | Cloud launch/resume works; all outputs durable | Training survives terminal disconnect | Restartable generation and accepted-data manifests | Evaluators pick complete exports, never partial writes |
| 19:00–23:00 | Profile actual request path and resolve packaging problems | Test the strongest data/goal challenger alongside baseline | Collect corrective trajectories from observed failures | Quick-screen every useful export; broader tests on promising ones |
| 23:00–03:00 | Independent offline audit; maintain champion | Continue strong branches; stop weak or redundant runs | Expand difficult sizes, distractors, fixtures and recovery states | Parallel case shards; paired comparisons and failure reviews |
| 03:00–07:00 | Prepare release candidate artifacts and architecture evidence | Consolidate the best recipe; compare raw/EMA if supported | Target remaining dominant failure modes | Reproduce gains and check inference budget on intended hardware |
| 07:00–09:00 | Load the exact candidate from a clean snapshot | Export candidates with full preprocessing metadata | Freeze candidate dataset revisions | Run promotion and real-cell cases; keep final seeds untouched until selection |
| **09:00** | Four-owner decision on champion and final challenger | Explain candidate differences | Explain coverage gaps | Present paired evidence and deployment constraints |
| **10:30** | Feature freeze; focused fixes only | No new architecture branch | No broad unvalidated data refresh | Final candidate evaluation and clean reproduction |
| **11:15** | Aim for final accepted submission | Preserve selected export | Preserve manifests | Record score/revision and inspect failures |
| **12:15** | Remaining retry opportunity if needed and cooldown permits | Support only targeted correction | Support only targeted correction | Recheck changed behaviour |
| **12:30** | Published submission cutoff | Preserve exact submitted artifacts | Preserve provenance | Prepare result evidence and presentation |

These are targets, not completed work. Record actual progress and blocked dependencies on the task board.

## The continuous loop

Maintain one continuing baseline. Add a second training branch when it changes a specific promising factor and evaluation can keep up. Evaluate immutable exports while training continues. Every failure diagnosis should create either a corrective-data task, an implementation fix or a bounded hypothesis.

Run the four workstreams concurrently. Do not leave evaluators idle waiting for a perfect policy: use early models to verify accounting and find gross errors. Expand evaluation/data workers before adding redundant long training runs.

Launch parallel core agents for ready code or experiment work. The thirteen-role map is coverage, not a requirement to start thirteen sessions. Run 2–50 optional Devin QA sessions only when distinct inexpensive checks are available: regression commands, manifest/file checks, documentation consistency and review of saved logs. QA reports go to the owning core worker; Devin does not run training, generate data, provision GPUs or make release changes.

## Evaluation and promotion gates

The following checks remain core-owned. Lightweight QA can independently reproduce cheap checks and inspect evidence, but cannot certify a real model by passing the hold-backend smoke test.

1. **Contract:** the actual model loads, acts legally and passes the official self-test; a hold-backend pass only validates scaffolding.
2. **Quick screen:** eight public episodes, four per task, on a fixed seed list.
3. **Promotion:** 64 paired public episodes, 32 per task, plus a separate 64-case composition/perturbation diagnostic suite when available.
4. **Deployment:** offline snapshot, startup/memory, complete request time and hardware compatibility.
5. **Final selection:** untouched cases once candidates are stable; preserve the best compatible submission.

Native policy/simulator work must be distinguishable from exact image-based practice. Results on our invented compositions must be labelled diagnostic, not official hidden-task scores. Current pack request limit is 90 seconds; use the conservative 60-second local gate until the dashboard discrepancy is resolved.

## Ambitious experiment order

| Priority | Experiment | Evidence required to continue |
|---|---|---|
| 1 | Correct FLUX baseline from audited real/sim demonstrations | Actual closed-loop task progress and legal output |
| 2 | More varied successful trajectories and recovery states | Higher completion on matched cases |
| 3 | Goal conditioning and visual-resolution comparison | Goal sensitivity plus improved generalisation within latency budget |
| 4 | Chunk length and request-path optimisation | Completion preserved and cumulative request time improved |
| 5 | BFL appearance augmentation | Geometry/timing retained and a matched training/eval gain |
| 6 | Cosmos comparison or a learned progress/failure critic | A bounded prototype beats the existing alternative within remaining time |

Give each exploratory job a resource/time envelope and an explicit promotion rule. A well-supported rejection is a useful result. Avoid growing the number of unmeasured model branches faster than the evaluator can rank them.

### Saturday comparison with the teammate plan

Keep the four owner lanes running. The vision and inverse-kinematics (IK) experiment gives the team a second way to move a part if FLUX adaptation takes longer than expected. Its value depends on what the cameras can locate in unfamiliar scenes. The four hidden tasks carry 75% of the total.

| Decision | Owner and first experiment | Evidence that changes the decision |
|---|---|---|
| Start a scripted vision + IK comparison alongside FLUX | Teammate 4 evaluates a bolt-to-tray prototype using contestant images, goal views, instruction and proprioception. Teammate 3 can use privileged state in a separate demonstration generator. | Score the standalone controller on the same public seeds as FLUX. Record missed detection, grasp, transport and release. Try a FLUX-to-IK handoff only if the scripted finish works from varied approach poses and paired runs improve. |
| Profile full requests early | Vikkash and Teammate 2 time observation decode, conditioning, model inference and serialization on the intended GPU. Log cold start and steady-state p50/p95. GB10 can provide a functional check. RTX PRO 6000 timings are the judging comparison. | At 1,200 steps and 16 applied actions per call, 75 calls get an average 1.2 s each under the published 90 s budget, or 0.8 s under the team's 60 s gate. At contact compare shorter chunks against this budget and completion. Treat 32 as a possible trained horizon, returning at most 16 actions per request. |
| Use light adaptation as the first training experiment | Teammate 2 fits UR-specific state/action projections and trains a small LoRA adapter where supported. Log trainable parameters, actual visual batch, loss, peak memory and windows/s. Export and reload offline. | Joint increments and absolute gripper remain the first output representation. An end-effector challenger needs validated forward kinematics, consistent palm frames and IK back to the event commands. Compare on the same cases. |
| Retain failed attempts with their provenance | Teammate 3 records attempts, verified completions, failed starts and successful recoveries separately. Use the supplied engine's native scene variation and generation seeds outside the evaluation banks. | Imitation uses accepted demonstrations and recovery segments. Failed transitions can supervise future-state or progress prediction once a baseline exists. Check the failure mask and parent-episode split before such training. |
| Defer expensive inference changes | The inspected BFL action path already returns actions after joint latent denoising. Profile it before adding a new cache or distilled action-only head. Cache episode-constant inputs first where the implementation permits. | Test cross-chunk reuse only if the measured bottleneck warrants it. Compare full-request latency, placement accuracy and recovery after stale observations. Distillation needs a working teacher and repeatable gain within the remaining time. |

The reported 2.5× cache result used Fast-WAM. It supplies a hypothesis for FLUX. The paper on failure-aware training supports masking failed actions in imitation. The BFL implementation is the authority for operations executed by our chosen model. [C³ache](https://arxiv.org/abs/2606.08962) · [FACT](https://arxiv.org/abs/2608.10232) · [BFL inference source](https://github.com/black-forest-labs/flux-action/blob/aea7863fbbbda1e282fa7bde2054e290bf09b3f8/src/flux_action/policy.py)

Keep Sunday's 10:30 freeze and 11:15 accepted-submission target. Acceptance at 11:15 would make 12:15 the earliest next acceptance under the hourly cooldown, leaving 15 minutes before the 12:30 deadline. Vikkash records the actual acceptance timestamp. Sponsor credit, any organiser advice and an accepted baseline each need separate confirmation.

## Coordination rhythm

Use short owner updates at milestones and when evidence changes the plan: completed artifacts, blockers, next measurable result and resource changes. A ten-minute four-owner checkpoint roughly every two hours is a working default; agents continue their bounded jobs between checkpoints. Keep a release candidate available while the team works on challengers.
