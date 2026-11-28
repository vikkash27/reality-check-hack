# Data contract and first audit

**The supplied real dataset's actions are absolute joint-position targets. The event's actions are increments to a commanded target. Verify this mapping before long training.**

## Authoritative supplied dataset

The uploaded [rules](competition/contestants/RULES.md#data-parts-and-models) identify:

- Repository: [`w3joe/reality-check-dataset`](https://huggingface.co/datasets/w3joe/reality-check-dataset).
- Revision: `v3.0`; record the resolved immutable revision when downloading.
- 93 real-cell episodes: human demonstrations and some policy rollouts.
- LeRobot v3, 20 Hz, wrist/left/right 640×360 images.
- `observation.state`: six measured joint positions in radians plus measured gripper opening.
- `action`: next absolute joint positions plus the gripper command.
- Gripper convention: 0 closed, 1 open.
- Tasks include `bolt_to_tray`, `bolt_to_fixture` and `nut_to_fixture`; the latter two are subskills of the combined public fixture task.

The earlier assumption that the demonstration dataset was unknown is superseded. These are pack-described properties; the team still needs to inspect actual downloaded episodes and metadata.

### Observed at the resolved revision

The audited `v3.0` resolved to `39a058fa0a71ab0ae60dbdc14a83bab9e4964551`: 90 episodes and 22,410 frames. The publisher describes the first six action values as the next *measured* positions. In consecutive retained rows they equal the next observed state. The seventh value is the current absolute gripper command. Preserve this distinction in every training export. A difference of two achieved poses supplies a proxy action label; reconstructing actual historical controller commands requires additional measurements. [Pinned conversion configuration](https://huggingface.co/datasets/w3joe/reality-check-dataset/blob/39a058fa0a71ab0ae60dbdc14a83bab9e4964551/conversion_config.json)

The audit found 59 human demonstrations, 31 policy rollouts, 14 rollout starts away from home, and no precomputed goal feature. All 90 selected recordings have provisional success labels from sampled review. Identify source episodes and review final frames before deriving goals. Keep off-home starts and transitions outside the step limits explicit in replay and filtering. [Pinned dataset card and curation](https://huggingface.co/datasets/w3joe/reality-check-dataset/tree/39a058fa0a71ab0ae60dbdc14a83bab9e4964551)

## Shared model-output boundary

The backend emits seven-channel **event commands**. The first six numbers add to the previous commanded target, not the current measured joints. The seventh is an absolute gripper opening. See the [API](competition/docs/api.md#how-actions-move-the-arm).

The data owner owns conversion; the learning owner verifies that its labels, model parameterization and inference output agree. The runtime owner verifies the boundary replay.

Do not use differences between measured joint states as if they were the teacher's commands. Servo lag and contact can separate measured position from the target.

If audited `action[t]` entries are successive commanded setpoints, their differences relative to the preceding commanded setpoint are the candidate event increments. Establish the first command's initial target and frame/action alignment from the data; the pack states episodes begin at the home pose. Check clipping, speed scaling, sampling cadence and command discontinuities through replay. Do not silently clip or relabel a bad trajectory and call it the same demonstration.

An alternative that trains absolute targets must implement an explicit, validated conversion to event increments before returning from the backend. It must account for the commanded-target history and applied limits. Either choice is acceptable only when training and inference conventions match.

The raw JSON end-effector pose uses an older palm convention than the current API. Use the documented joint-state fields initially; add end-effector features only after an explicit frame conversion is validated.

## First audit deliverable: DATA-01

1. Record the resolved dataset revision, feature schema, task names, image streams, timestamps and lengths.
2. Inspect representative approach, grasp, transport and release segments. Separate human demonstrations from policy rollouts where metadata permits.
3. Label verified success, failure and uncertainty. Do not assume all 93 episodes are successful.
4. Check action/state timestamp alignment, joint order, radians and gripper direction.
5. Audit the proposed target-to-increment mapping and replay a small sample against the public interface. Quantify changed/clipped commands rather than hiding them.
6. Split by source episode and scenario family before generating clips or augmentations. Fit statistics on the training split only.
7. Produce one small reproducible training batch with inspectable inputs and target values.

Return the manifest, audit report, inspected episode IDs, conversion tests/replay results and unresolved ambiguities. No GPU-heavy training depends on unaudited label assumptions.

## Goal-image construction

The API provides three finished-scene goal views. Their presence as precomputed fields in the real dataset is not yet verified. Inspect the schema rather than inventing a feature name.

If deriving goals from final frames, use only verified successful episodes, maintain the wrist/left/right roles and keep goals associated with the same scene/episode. A failed final frame is not a successful target. Preserve every derived clip's parent episode and split. Evaluate whether these goals match the semantics and camera geometry of evaluation goals.

## Generated and augmented data

Generated trajectories should save intended commands, applied commands when available, measured states, all views, instruction, goals, success predicates and randomisation parameters. Record attempted and accepted counts per scenario family.

Successful recovery segments are useful imitation targets. Failed commands remain useful diagnosis/critic data but are not automatically desirable behaviour-cloning labels. Native coherent randomisation comes first. Video edits must preserve contact geometry and align by timestamps; independently edited views or clips require validation before inclusion.

## Minimum manifest fields

| Field | Purpose |
|---|---|
| Source repository/revision and episode ID | Reproduce the original data |
| Parent trajectory/family and split | Prevent overlap between training and evaluation |
| Camera order, timestamps and FPS | Preserve visual/action alignment |
| State/action convention and conversion revision | Make command semantics explicit |
| Task/instruction and goal provenance | Preserve task conditioning |
| Outcome/segment labels and confidence | Distinguish success, recovery, failure and uncertainty |
| Transformation parameters and output checksums | Reproduce generated variants |

Store raw data and checkpoints outside Git. Version small manifests, conversion code and audit summaries with the repository.
