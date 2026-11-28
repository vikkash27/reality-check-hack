> Updated for the uploaded participant pack. Read `../docs/PACK_UPDATE.md`, `../docs/DATA_CONTRACT.md`, and `../docs/team/ROLES.md` first. This research background contains proposed model choices, not measured implementation results. The current task map is `agent_tasks.json`.

# Reality Check robotics strategy and agent playbook

Updated 28 November 2026, London time. Team: Vikkash Sureshkumar plus three teammates. Objective: qualify near the top of the simulation leaderboard, then succeed with the same submitted policy on the real UR12e and Robotiq 2F-140.

The main policy is FLUX.3 Action. Use the organiser's public MuJoCo environment for data generation and evaluation, and its pinned runtime for deployment. Keep a continuing baseline while independent experiments improve data coverage, goal conditioning, recovery and latency. Coordinate four human owners, thirteen core capability roles through Codex/Cursor/Antigravity and a separate pool of two to fifty lightweight Devin QA sessions.

This is a campaign specification. Research and source inspection are complete for this revision; implementation, training throughput and policy scores remain to be measured.

## Immediate decisions

1. Use the public contestant pack, not a reconstructed competition environment. It includes the arm, gripper, fixture, calibrated cell, public tasks, scorer and practice runner.
2. Adapt FLUX.3 Action base to the event's seven command channels. Use the standalone new-embodiment training route.
3. Use coherent native simulator randomisation first. BFL video editing is an additional appearance experiment; Cosmos is a later challenger.
4. Train and evaluate in parallel on separate allocations. Evaluate immutable checkpoints and freeze the seed sets.
5. Use Rerun for synchronized failure inspection. Provisioning an annotation platform must not delay the first scored policy.
6. Use the available coding-agent capacity for independent deliverables, experiments and audits. Every job has an owner, input revision, acceptance check and output path.
7. Preserve a deployable champion throughout the weekend. Promote challengers through measured gates.
8. Aim to accept the final submission by 11:15 Sunday, leaving the hourly retry opportunity before the 12:30 cutoff.

## Verified competition resources

The complete public pack is [lucasucal/reality-check-contestants](https://github.com/lucasucal/reality-check-contestants). The inspected revision is **8eda78fe605407ff01de3f8d2ab461b2601a3c72**. It is generated from organiser source; PUBLISHED_FROM records d2d6c871a9060acb7b6a440af7eaf8979afe7d21.

Start with [the participant guide](https://github.com/lucasucal/reality-check-contestants/blob/main/contestants/README.md), [API](https://github.com/lucasucal/reality-check-contestants/blob/main/docs/api.md), [rules](https://github.com/lucasucal/reality-check-contestants/blob/main/contestants/RULES.md), [practice](https://github.com/lucasucal/reality-check-contestants/blob/main/contestants/PRACTICE.md), [submission](https://github.com/lucasucal/reality-check-contestants/blob/main/contestants/SUBMIT.md), and [known issues](https://github.com/lucasucal/reality-check-contestants/blob/main/contestants/KNOWN-ISSUES.md).

The pack contains exact UR12e and 2F-140 models, fixture_v3 geometry, cell calibration, selected converted ProjectSim assets and the public tasks bolt_to_tray and bolt_and_nut_to_fixture. Its engine is **MuJoCo 4.0.1**. This supersedes the earlier Isaac proxy plan. Isaac, Arena and Newton remain optional development tools rather than dependencies of the primary solution.

The broader [ProjectSim hardware pack](https://huggingface.co/datasets/projectsim/simready-hardware) has 204 assets, representing 51 sizes in four materials, plus Workshop, Carpeted office and Industrial bay. Its USD physics variants are disabled by default and its threads are cosmetic. The competition already vendors the selected converted assets, so importing all 204 USDs is unnecessary for the main path.

The uploaded pack identifies w3joe/reality-check-dataset v3.0: 93 real episodes, including human demonstrations and policy rollouts. Its actions are next absolute joint targets; validate conversion before using event-increment training targets. Goal-image availability and success labels require inspection. The supplied starter is a contract example, not a proven high-scoring FLUX UR policy.

## Contract facts that every agent must use

The current API is schema v3, contract v0. Each observation has three current RGB views and three goal RGB views, all 640 by 360, plus instruction and proprioception. The goal views depict the same episode's completed scene.

The output is six joint increments and an absolute gripper opening. Increments accumulate onto the commanded joint target; they are not offsets from measured joints. Each step is 50 ms, each increment is clamped to 0.05 radians, and the gripper uses 0 closed and 1 open. A response may contain one to sixteen steps. The servo uses a 0.1 s lookahead. TCP and elbow speed scaling can further reduce an applied increment.

There are six tasks, two public and four hidden, with four repetitions each. Hidden tasks carry 75 percent of the weighted total. A repetition has 1,200 control steps or 60 simulated seconds. The current public API and rules allow 90 seconds of cumulative request time, including transport. The earlier dashboard screenshot showed 60 seconds; the dashboard's actual enforced limit is authoritative. Our acceptance gate uses the stricter 60 seconds until a current run confirms the limit.

The source details are in the [pinned API](https://github.com/lucasucal/reality-check-contestants/blob/8eda78fe605407ff01de3f8d2ab461b2601a3c72/docs/api.md) and [rules](https://github.com/lucasucal/reality-check-contestants/blob/8eda78fe605407ff01de3f8d2ab461b2601a3c72/contestants/RULES.md).

### Consequences for implementation

Keep commanded targets and measured state separate in logs and data. A delta reconstructed from consecutive measured joint positions is not necessarily the command the teacher sent. Episode state, frame history and action queues reset on a new episode. Duplicate observation identifiers must return the same action without advancing internal state twice.

Use the simulator's own boundary functions when tracking applied increments. Simple summation is exact only when neither target clipping nor speed scaling changes the command. Prefer commands comfortably inside those bounds.

At sixteen actions per call, a full repetition needs 75 requests. A 90-second budget permits 1.2 seconds per request on average; a 60-second budget permits 0.8 seconds. Target roughly 0.6 seconds average under the stricter gate to leave overhead margin. Check total request time and tail latency, not only model forward time.

At eight actions per call there are 150 requests: 0.6 seconds each under 90 seconds, or 0.4 seconds under 60 seconds. Shorter chunks are a measured contact-control experiment, not a free improvement.

### Task distribution

The current rules specify grey PLA parts. Instructions distinguish kind, size or relative position; they do not use material or colour to identify targets. The kit includes three bolt sizes, three nut sizes, an M33 washer and smaller clutter. A decoy in a goal seat scores zero. Train size discrimination, correct-object selection, complete placement and recovery.

Use all four supplied rooms, including real_cell. Native randomisation can keep current and goal views coherent. The simulator omits sensor distortion, rolling shutter and noise, making modest calibrated image corruption a useful separate sim-to-real experiment.

## FLUX policy implementation

BFL documents adapting its base with new action heads in the [new embodiment guide](https://github.com/black-forest-labs/flux-action/blob/main/docs/embodiments.md) and [fine-tuning guide](https://docs.bfl.ai/flux_3/flux3_action_finetuning).

Our initial configuration is an implementation choice, not a published UR benchmark:

| Setting | Initial choice |
|---|---|
| Base | black-forest-labs/flux-3-action-base |
| Embodiment | New ur12e head |
| State | Six measured joint positions and gripper opening |
| Targets | Six recorded runner increments and absolute gripper opening |
| State and action width | Seven each |
| FLUX action parameterization | absolute |
| Gripper inversion | None |
| Cadence | 20 Hz |
| Predicted and initially executed horizon | Sixteen actions |
| Visual input | Three current streams and three fixed goal streams |
| Normalisation | Separate state and action statistics fitted on training episodes |

**The runner's joint_delta name and FLUX's joint_delta option mean different things.** Using FLUX absolute preserves the recorded event commands. Its joint_delta transformation would difference dataset commands and reconstruct them against measured state, which is the wrong default for this dataset. See [BFL setup](https://github.com/black-forest-labs/flux-action/blob/main/docs/setup.md).

Use a two-row, three-column grid in a fixed order: current wrist, left, right; then goal wrist, left, right. Keep each goal frame fixed through the window while the current streams contain the actual temporal sequence. This adapts the model to goal conditioning; it must be trained and tested. Do not put a goal frame in place of an actual future observation.

Run a small visual-resolution pilot. A proposed 384 by 1024 canvas gives about 192 by 341 pixels per tile; 576 by 1536 gives about 288 by 512 at 2.25 times the pixel count. Inspect whether the smallest target and pocket remain distinguishable before accepting the smaller canvas. Test goal shuffling to check that the trained policy uses the target arrangement.

The raw real dataset uses absolute target labels. This configuration assumes those labels have already been audited and converted into event increments. Do not apply it blindly to the raw dataset.

Use successful demonstrations and successful corrective segments for action imitation. Failed episodes are valuable for diagnosis, recovery-state selection and critics; their bad commands do not become good demonstrations merely because they are added to the dataset.

### Training gates

Before six-view training, inspect whether the real dataset has goal images. Use confirmed successful final frames from the same episode or exact simulator goals; never label failed finals as goals.

Before a long run, complete several full backward updates with the trunk unfrozen and the intended optimizer, EMA, batch shape and visual resolution. Record peak memory, update time and effective samples per second. Frozen-head warmup alone underestimates the real memory requirement.

Start one continuing baseline from original and validated simulator data. Export an immutable checkpoint periodically, initially about every thirty to forty-five minutes. Compare raw and EMA exports through rollouts. Add a second training job when it tests a specific promising difference and evaluation can keep up.

Freeze the visual/text encoders initially where the supported recipe does so. Use the official standalone trainer for the new embodiment. LoRA or head-only variations are separate, bounded experiments; the SO-101 adapter recipe is not automatically a complete UR adaptation.

## World models and sponsor use

### FLUX provides the main world and action model

FLUX learns actions with future visual structure. Our main use is task-specific post-training on aligned six-view sequences and UR commands. A deployed policy first needs to return legal commands reliably within budget.

A future-latent progress critic is a stretch experiment. Train it on real rollout outcomes including failures. Exclude fixed goal tiles from any predicted-future visual similarity score; otherwise the scoring function can reward the goal image that was already supplied. Candidate ranking must improve actual closed-loop completions before deployment.

### Native simulation produces new behaviours

Use the exact engine for object starts, camera perturbations, fixture pose, lighting and rooms. A scripted expert or teleoperation teacher can use simulator state during data generation. The submitted policy still receives only the declared observations.

Prioritise reachable grasps, tool clearance, consistent approach orientation, verified placement and recovery from small errors. Generate new trajectories, not merely appearance copies. Retain attempted and accepted counts for each scenario bin so successful filtering does not silently remove difficult cases.

Mimic-style trajectory adaptation is useful as an idea: transform subtask paths into object/fixture frames, replay them through the actual engine, and retain valid completions. Importing Isaac Lab Mimic wholesale would require a new integration and is unnecessary before this works.

### BFL video editing supplies appearance variants

The talks explicitly offered video-editing credits. [FLUX Video Edit](https://docs.bfl.ai/flux_tools/flux_video_edit) accepts a clip and prompt through /v1/flux-tools/video-edit-v1. Clips are limited to fifteen seconds and fifty MiB; output is 24 fps, up to 720p. It has no documented multiview consistency control or mask input.

Pilot a small set of successful ten-second clips. Change one nuisance factor, such as moderate illumination or background appearance. Preserve shape, identity, timing, object count, fixture geometry and contact events. Align the edited 24 fps output to the original 20 Hz timestamps. Never zip frame indices or join training windows across separately edited seams.

Use native simulation for fully coherent six-view changes. For edited data, preserve the wrist and critical foreground where practical, validate corresponding goal/current cues, and reject altered contacts or hole geometry. Start accepted edits as a small sampling fraction, such as ten percent, then promote only if held-out rollouts improve.

### NVIDIA is an optional challenger after the native pipeline

[Cosmos3 Nano Sim Transfer](https://huggingface.co/nvidia/Cosmos3-Nano-Sim-Transfer) is a candidate for controlled rendering changes. A model that generates plausible footage is not automatically a reliable contact simulator. Its action and camera interfaces must match before using it to rank UR futures.

Use Cosmos only for a bounded comparison against the BFL/native augmentation baseline. GR00T Dreams and inverse-dynamics generation would need a compatible UR action mapping and verified labels; they are not immediate substitutes for the exact engine's trajectories.

### Rerun, Prolific and Encord

Use [Rerun](https://rerun.io/docs/logging-and-ingestion/import/lerobot) now for synchronized cameras, goals, joint state, commanded targets, gripper, action chunks, timing and outcomes. Write recordings outside the submitted policy path.

Prolific can supply reviewers; Encord can supply the labeling/review interface if the account arrives quickly. Begin with about twenty clips and a fixed failure vocabulary. Label object-selection errors, missed grasps, drops, alignment failures, apparent success, uncertainty and first failure timestamp. Human video judgments do not establish millimetre seating or produce joint-command trajectories.

Use Codex, Cursor and Antigravity for coding and experiment operation. Devin performs lightweight review of small metadata, logs and check results only. The final policy remains offline.

## Four human owners and thirteen core agents

Vikkash owns overall prioritisation, the experiment queue and final integration decisions. The other three teammates own learning, simulation/data, and evaluation respectively. Adjust names to strengths without changing the interfaces.

| Human owner | Core agents | Deliverables |
|---|---|---|
| Vikkash and runtime owner | Contract adapter; offline packaging; latency and deployment | Passing v3 interface, pinned runtime, replayable release |
| Teammate 2 and learning owner | FLUX embodiment; training and export; goal and recovery modelling | Correct labels, continuing baseline, tested improvements |
| Teammate 3 and data owner | Expert generation; scenario coverage; augmentation and curation | Validated trajectories, immutable data manifests |
| Teammate 4 and evaluation owner | Benchmark runner; Rerun and failure inspection; independent reviewer | Paired comparisons, failure evidence, promotion recommendation |

Add one mission lead agent over these twelve specialists. It maintains the contract, dependencies, decisions and job queue; it does not rewrite every implementation.

### Model and provider routing

Use GPT-6.2 Astra with High reasoning for the lead, action-semantics review and difficult debugging. Use GPT-6.2 Sol with High reasoning for substantive implementation. Use Medium for mechanical changes with a precise acceptance test. Use GPT-6.1 Terra for visual rollout inspection when available.

Use the strongest suitable model already available through Antigravity as an independent reviewer or bounded alternative designer. Cursor is useful for rapid local debugging and integration. Give Devin bounded CPU QA checks and independent artifact reviews. Core providers own construction, GPU evaluation and training operation. This is a task-routing recommendation rather than a claimed benchmark ranking of provider labels.

Use Extra High or Ultra for a bounded problem where deeper reasoning changes an important decision. Use Fast for the lead or an implementation blocking idle GPUs when the connection supports it. Bulk background workers can use Standard while other work proceeds.

T3's [usage documentation](https://github.com/pingdotgg/t3code/blob/main/docs/user/usage.md) describes cost as an API-equivalent estimate, not necessarily the subscription bill. The same account on several hosts shares its quota. The [Codex provider guide](https://github.com/pingdotgg/t3code/blob/main/docs/user/providers-codex.md) says Fast/Ultrafast are unavailable through T3's ChatGPT-sharing connection; its existing CLI connection is the documented alternative.

### Devin supports lightweight QA

The latest user direction reserves Devin for two to fifty lightweight QA sessions. Use `configs/agent_routing.json` and `docs/team/QA_PLAYBOOK.md`. It does not own architecture, substantial implementation, training, data generation, GPU jobs, deployments, merges or submissions.

Assign a fixed revision and one small review slice: contract/unit checks, metadata, snapshot inventories, saved results, documentation consistency or cheap deterministic reproduction. Ordinary jobs have a twenty-minute CPU envelope and return severity, evidence and reproduction steps. A core owner fixes and verifies issues. Expand only when independent artifacts exist and owners can use the findings.

Core implementation remains with the four human owners and Codex/Cursor/Antigravity. Heavy jobs run on the provisioned compute and can proceed in parallel throughout the night. Agent session limits do not create GPU quota.

Use isolated worktrees for source writers and unique report directories for QA. T3's thread guide distinguishes an isolated worktree from a new thread sharing the same checkout. The existing shared project is https://github.com/vikkash27/reality-check-hack; preserve it when integrating this scaffold.

### Required handoff

Every worker returns: task ID, input commit, owned paths, output commit or artifact path, exact verification command, observed result, unresolved issue and recommended next action. Use short handoffs. Keep the long context in the shared playbook and source files rather than copying the whole conversation into every agent.

Each experiment also records dataset revision, scenario family, seed set, model/export hash, runtime digest, hardware, elapsed time and cost estimate. Write outputs under unique run IDs. Treat datasets and exported checkpoints as immutable.

## Compute allocation

There are four independent budgets: coding-provider usage, BFL/API credits, Modal GPU/CPU spend, and the competition's cumulative request time. Spending one does not expand another.

Start with a measured FLUX backward-pass pilot, one native evaluation shard and one rendering/data worker. As soon as those function, scale to one main distributed training job, a second evidence-backed candidate, four to eight RTX evaluation workers and several data-generation workers. The official MuJoCo engine uses GPU rendering when configured; it does not become massively vectorized GPU physics simply because it runs on Modal.

Current [Modal list rates](https://modal.com/pricing), converted to hours: H100 3.9492 dollars, RTX PRO 6000 3.0312 dollars, L4 0.7992 dollars. CPU, RAM and other charges are additional.

An ambitious planning envelope is two eight-H100 jobs for twelve hours, eight RTX evaluation workers for twelve hours, and eight L4 data workers for twelve hours. The GPU-only arithmetic is approximately 1,126 dollars. This is a budget illustration, not a requirement to keep every worker active for all twelve hours. Actual GPU quota, throughput and candidate usefulness determine allocation.

Against the announced 2,000-dollar credit amount, use a working allocation of roughly 1,200 for core experiments, 400 for refinement/retries and 400 held for final validation. Reallocate after the first throughput measurement. Do not reserve scarce training GPUs for idle coding agents.

### Running the official stack on Modal

The Docker-based practice launcher needs Docker. Modal's current [Sandbox documentation](https://modal.com/docs/guide/sandboxes) supports Docker with its VM runtime, while GPU Sandboxes use gVisor. Use a native-process worker for the scalable GPU loop.

Build from the pinned amd64 v13 image using [Image.from_registry](https://modal.com/docs/guide/existing-images). Override its development entrypoint and start the actual rc_runtime loader manually. Run the public engine, policy server and native rc_runner.practice as separate localhost processes. Set the native runner's readiness timeout to 1800 seconds; its default is too short for large-model loading.

Each shard gets its own engine and policy. Do not interleave episodes through a single stateful policy instance. Sharing a GPU between rendering and policy inference is useful for throughput, but isolate inference for comparable latency measurements.

Keep an exact Docker-based practice test on a suitable Linux GPU host for release candidates. A native Modal run does not automatically reproduce read-only mounts, uid, network denial or all combined memory accounting. Spark tests exercise arm64; official scoring uses amd64 RTX PRO 6000.

## Evaluation ladder and promotion rules

### Gate 1 Contract and data integrity

Verify manifest schema, real load and act execution, all six images, finite values, shapes, target accumulation, gripper convention, new-episode resets, identifier echoes and chunk boundaries. The starter self-test must say ALL PASS; CONTRACT ONLY does not establish that model loading worked.

Audit at least several full source episodes visually. Check action/state timestamps, gripper inversion, commanded versus measured positions and goals. Split by source trajectory and scenario family before creating any augmentation.

### Gate 2 Cheap closed-loop screen

Use the two public tasks on a small fixed seed set, initially four seeds per task. This screens catastrophic regressions; it does not establish broad generalisation. Record completion, points, precision, finishing steps, request time, clamps, held steps and failure phase.

### Gate 3 Broad local comparison

Use both public tasks across thirty-two fixed unseen seeds, producing sixty-four paired episodes. Add a separate sixty-four-episode suite of legal compositions and controlled perturbations. Those invented compositions are our diagnostic benchmark, not the official hidden tasks.

Stratify cases by object size, distractor similarity, object pose, fixture pose, camera perturbation, room, illumination and contact difficulty. Include a real_cell slice. Keep another unseen seed bank untouched until the last candidate comparison.

Use paired differences on the same cases. Bootstrap at episode or scenario-group level where appropriate, not at frame level. Promote for improved completion and score with no material hard-slice regression, while meeting latency and memory gates. Small uncertain differences trigger a few targeted repeats rather than a sweeping retrain.

### Gate 4 Robustness and recovery

Test missed grasps, object slip, small placement offsets, ambiguous sizes, mild camera corruption and late-episode recovery. Test distractors near targets and already completed placements. Penalise disturbing a correct placement.

Use goal-shuffle and instruction-shuffle diagnostic runs separately from scored comparisons. They reveal whether the policy actually follows the task, but intentionally inconsistent goals are not training demonstrations.

### Gate 5 Deployment and submission

Test the exact HF revision and Git commit in the pinned image with offline loading. Verify the full snapshot includes encoders, VAE, processor, tokenizer and all configurations. Inspect load/warmup duration because the policy restarts before each task. Preserve all required model licences.

Use hourly accepted submissions strategically: first establish a valid scored baseline, then submit the strongest candidate whose result can change a decision. Keep the best known code/weights pinned and available. The current rules say the best submitted policy runs unchanged in the real final.

## Why completion and recovery come first

A completed repetition receives at least seventy points; incomplete progress is below fifteen. At perfect precision, halving completion time adds ten points. Therefore a change that materially raises completion can be worth more than a moderate speed gain.

As an illustration, if a successful run is worth eighty-five and a failed one ten, a ten percentage-point increase in completion adds 7.5 expected points. Halving time at seventy percent completion adds seven expected points. These are planning calculations, not measured performance.

Prioritise correct object, reliable grasp, successful seating, stable release and verification. Then improve travel time and chunk efficiency. Grey PLA parts make fine geometry and relative size more valuable than material-based classification.

## Experiment portfolio

Maintain a champion and a challenger. The initial order is:

1. Correct FLUX adapter and original-data baseline.
2. Verified native simulator demonstrations with coverage balancing.
3. Goal conditioning and image-resolution comparison.
4. Corrective recovery data.
5. Chunk horizon and inference optimization.
6. BFL appearance augmentation with strict timing and geometry checks.
7. A geometry/IK teacher or bounded placement refinement if it improves observed failures.
8. Optional world-model critic or Cosmos comparison after the core pipeline wins its gates.

Use the attached experiment queue to assign exact hypotheses and promotion conditions. Prefer changes that address the current dominant failure class. A failed hypothesis is useful when it eliminates a branch promptly and leaves reproducible evidence.

## Weekend checkpoints

The schedule is London time. Shift the Saturday milestones by the actual start time; protect Sunday gates.

| Milestone | Required result |
|---|---|
| First 30 minutes after implementation starts | Pinned source, runtime, ownership, one successful starter practice |
| First 90 minutes | Correct data conversion and FLUX load/act smoke in v13 |
| Saturday afternoon | First trained policy and an accepted official submission |
| Before venue closes at 19:00 | Continuing training, validated generation, unattended evaluation and restartable outputs |
| Overnight | At most a few justified training branches, many independent evaluation/data shards |
| Sunday 09:00 | Rank candidates on frozen suite and real_cell slice |
| Sunday 10:30 | Feature freeze; only measured low-risk fixes |
| Sunday 11:15 | Target final accepted submission |
| Sunday 12:15 | Retry opportunity if the previous accepted run failed and cooldown allows |
| Sunday 12:30 | Published submission deadline |

A human owner checks each pod at meaningful milestones. Agents continue bounded tasks autonomously between them. The four teammates should review the evidence and collect useful data rather than relay routine questions between agents.

## Updating the strategy as information arrives

Keep facts, decisions and hypotheses separate. New organizer material is a fact candidate; a model improvement is an empirical result; a proposed technique is a hypothesis. Each update records its source, affected tasks, required rerun and decision change.

| New evidence | Automatic response |
|---|---|
| API or runtime revision | Diff contracts; rerun loading and action tests; invalidate incompatible results |
| New teleoperation dataset | Audit convention and cell revision; split before augmentation; compare quality and coverage |
| Old-cell demonstrations | Regenerate or explicitly adapt and validate; do not silently mix them |
| Dominant selection failures | Improve size/goal discrimination and distractor data |
| Dominant grasp failures | Improve grasp diversity, camera visibility and corrective demonstrations |
| Dominant seating failures | Focus contact alignment, tool orientation and recovery |
| Request budget failures | Profile decoding, queueing, model inference and chunk length |
| Public gains but hard-slice regression | Keep champion; examine overfitting and sampling balance |
| New real-arm calibration | Update transforms; regenerate relevant data and rerun real_cell checks |
| Extra GPU or agent capacity | Expand ready independent shards or a justified challenger |
| New lower resource limit | Re-run deployment gate before promoting any candidate |

Questions answerable from public source or measurement belong to the agents. Private account access or newly unpublished organizer decisions remain explicit dependencies, with a conservative working choice where possible.

## Current open measurements

The actual teleop dataset quality, timestamp alignment and goal-image availability, actual FLUX throughput on six views, training memory, best resolution, useful synthetic-data ratio, GPU concurrency quota, enforced current memory limit, and transfer to the physical arm require observation. None prevents starting the public-engine baseline.

The earlier assumption of a missing public simulator is resolved. The assumption of a single goal image is resolved by schema v3. The broad four-material library does not imply material-conditioned hidden tasks. The current public docs' ninety-second request budget does not erase the earlier dashboard discrepancy; the stricter local gate handles it.

## Source register

Core competition sources are the pinned contestant repository and its API, rules, practice, submit and known-issue files. Supporting sources are BFL's action guides and video-edit documentation, ProjectSim's hardware card, NVIDIA's Cosmos model card, Modal's platform/pricing documentation, T3's provider/worktree/usage guides and Rerun's documentation.

The portable pack includes a machine-readable source and decision register, prioritized experiments, agent tasks, and a lead-agent kickoff brief. Reopen mutable main-branch URLs before changing a pin; preserve the revision used by every run.
