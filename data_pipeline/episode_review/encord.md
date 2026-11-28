# Encord episode review

The private renderer's MP4, JSON sidecar and review manifest connect each native parent and applied-action stream to its review timeline. The production Encord project is [Reality Check — Dexterous FLUX Review](https://app.encord.com/projects/view/56cf9a2a-b5a3-4bd9-8b4f-f2a4b57db541/workflow). The integration operator owns media registration and its authorization. The label worker reads and labels explicitly enrolled data units.

## Prepare a private batch

Run on the machine or Modal volume containing the verified native source and rendered media. Python needs NumPy for the native phase array. The default invocation reads only local files.

```sh
python -m data_pipeline.episode_review.encord \
  --manifest "$REVIEW_MANIFEST" --enrollment "$MEDIA_ROOT/inventory.json" \
  --media-root "$MEDIA_ROOT" --out "$PRIVATE_OUTPUT"
```

The content-addressed output records each video hash, episode and action hashes, classification IDs and proposed timeline notes. Before enrollment, every remote data hash is null. Retrying the same input produces the same file. A multibatch capture inventory requires a separate binding for each source manifest. The exact source manifest and trajectory must be accessible to build the notes. Use `--source-root` to point at a relocated private shard. The worker checks its source bytes against the manifest digests.

Each transition in the privileged teacher's commanded phase sequence has an explicit native control step and time. The rendered film can hold an older camera sample between captures. Every marker carries that capture step and time and leaves visual visibility unknown. The last frame carries the post-step terminal result, aggregate pinch-contact steps and release/settling evidence. An exact replay witness can also supply post-step pad-contact changes and the first bilateral 25 mm lift. Without that witness the first contact time stays unknown. The matched development teacher and learner use participant observations; their privileged diagnostics serve as review evidence. Their source JSON has no camera recording.

## Bind actual remote rows

After confirmed registration, copy the relevant entries from the renderer inventory into an operator-owned JSON envelope. Add the returned Encord data hash to each clip. Preserve its exact `file`, `sha256`, `frame_count`, `episode_hash` and `action_hash`. The envelope has `project_id`, `dataset_id` and `clips`. Use one source manifest per envelope. An Encord display title alone cannot establish media identity. The worker checks local bytes, renderer sidecar, remote dataset, title and frame count. The four preexisting review clips are protected.

The live worker uses `encord==0.2.3` and `encord-agents==0.2.12`. Supply the team's existing SDK authentication through its environment or `--ssh-key-file` on the authenticated host. Pass the operator envelope as `--enrollment` and add `--apply` to the private command. Start with the first registered clip. The per-row receipt persists after each successful readback so an interrupted batch can resume.

The worker uses Encord Agents' `QueueRunner`, which accepts individually addressed tasks. Task lookup includes the enrolled data hash. It writes deterministic automatic `Frame · Observation note` classifications in the existing Agent stage, preserves human edits, and reads back each classification's identity, frame, text and automatic origin. SDK v2 reconstructs the nested static-answer origin incorrectly, so the worker verifies the raw saved answer as well. The `Predictions ready` pathway sends verified rows to `Review 1`. A retry verifies rows already in Review. On Modal, the editor calls `label_one(client, bound_item)` for the enrolled row and returns the verified pathway after readback. [Encord Agents runner](https://docs.encord.com/agents-documentation/Task-Agents/Execution/Runner-Intro)

The project and existing dataset had one matching collaborator at inspection. The earlier four-video backing folder had the same owner, zero groups and no parent. Workspace admins can access stored files. No owner-only ACL is available at folder creation in the pinned SDK. The operator manages the newly authorized media destination. [Encord file access](https://docs.encord.com/platform-documentation/Curate/index-files)

## Return a human decision

A reviewer can add a separate manual `Frame · Observation note` at an unused frame. Supply JSON with `schema` set to `reality-check/human-adjudication/v1`, `classification_id` set to the episode summary's UUID, `decision` set to `keep`, `hold` or `exclude`, and `annotations` set to a list. Each annotation records a field, value, source, provenance and confidence using the private review schema. A decision can retain or tighten the native gate.

Re-run the enrolled command with `--pull-decisions` in place of `--apply`. It verifies the pinned proposals, reads the reviewer's author metadata and emits a private review export against the current batch revision. The local intake CLI accepts the returned review file through `--reimport`. Pending reviews retain their existing decision. Changed automatic labels, ambiguous manual notes and unrelated annotations require inspection before reimport. The Agent worker never marks a human review complete.
