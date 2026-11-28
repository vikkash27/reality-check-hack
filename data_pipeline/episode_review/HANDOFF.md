# Development episode review and learner inputs

**DATA-EPISODE-REVIEW · Core data lane · Vikkash / simulation-data owner.** Built from `f9b931e` on `data/episode-review`. The inputs are team practice recordings. Native MuJoCo provides actions, measured state and terminal scores. Review metadata is separate from model inputs.

## Reproduce an intake

From the repository root, point `NATIVE` at the expanded-native producer's completed shard directory (or its parent), `PAIR` at the action-corrections paired diagnostic JSON, and `STORE` at a private output directory. The adapter checks each journal, shard manifest, trajectory, learner window and current/goal camera mapping. Review runs on a private Modal volume or a local copy. Each invocation is finite.

```sh
python -m data_pipeline.episode_review --native-root "$NATIVE" --pair "$PAIR" --out "$STORE" > receipt.json
python -m data_pipeline.episode_review --manifest "$(jq -r .manifest receipt.json)" \
  --reimport "$(jq -r .export receipt.json)" --out "$STORE"
python -m data_pipeline.episode_review.learner --store "$STORE" --out "$LEARNER"
```

Re-run discovery after the native producer publishes a completed shard. For an existing cloud job, pass its immutable producer receipt to the Modal import command in [modal.md](modal.md). A new batch can include earlier episodes. The learner export groups by episode and action identity across batches. A hold or exclusion from another batch vetoes imitation admission. Its immutable export contains a checksum-backed `manifest.json` plus `recovery-review.json`. The latter includes diagnostic provenance and eligibility. Apply an attributed local peer decision by editing `decision`, `reviewer` and `annotations` in a copy of the export and running the reimport command against the original manifest. A decision can keep a gate, place an episode on hold, or exclude it. Missing/duplicate identities, changed actions, mismatched manifests and attempts to upgrade failed actions are rejected. A new peer decision requires rematerialising the learner export.

## Inputs to the bespoke network

Read `instruction` from the window index and load only the six current/goal RGB arrays, the measured seven-value state, and the 16×7 applied-action target from each eligible NPZ. Keep layouts grouped by `scene_group` when assigning independent validation. Every seventh target channel is an absolute gripper opening. The first six channels are increments to the commanded joint target. Teacher phase, task family, simulator pose, source privilege, terminal score and peer review stay in the audit manifest. Candidate inference has no dependency on this package.

The recorded expanded-native teacher used privileged simulation state for planning. The historical paired diagnostic used TransferDispatchPolicy and a previous FeedbackPolicy comparator. Preserve those identities in comparisons. For new from-scratch candidate diagnostics, wrap the policy call with the existing evaluation NativeJournal recorder and pass a sibling JSON enrollment with `--candidate-enrollment`. Set `schema=bespoke-native-practice/v1`, `scope=team_practice`, `split=train` or `dev`, `policy=end_to_end_bespoke`, `initialisation=from_scratch`, `privileged_policy_inputs=false`. Supply the journal filename, matching seed and family, SHA-256 of the journal, reset, current checkpoint and initial checkpoint under the field names in [candidate.py](candidate.py). The evaluator owns those attestations. These journals record issued policy commands and applied counts. Successful candidate runs need a separate native action replay before they could serve as imitation evidence. No live candidate was enrolled in this pilot.

## Encord media and review

`python -m data_pipeline.episode_review.media --manifest "$MANIFEST" --out "$WAVE"` produces one H.264 MP4 per eligible episode, a per-clip source map and an incrementally published inventory. It places the wrist, left and right observations above their matching goal views. Held observations are labelled with their source step and display interval. A reviewer can relate an action to a displayed frame while preserving the difference between native event time and camera sampling time.

`failure_replay` replays a selected rejected practice trajectory through the mixed-scene producer and native engine, compares every applied row, measured state and post-step physics hash, checks the score and protective stops, then renders the recovered camera evidence. Recovered footage retains its critic/recovery gate. For a producer in another checkout, supply `--producer-root` and `--engine-dir`. Use the same platform, native engine and MuJoCo version as the source capture. The replay attestation accompanies the clip. Geometry variants require the generator, source revision, mesh digest and native compiled collision witness described in [NATIVE_INPUT.md](NATIVE_INPUT.md).

The live operator owns first-wave recording registration in project `56cf9a2a-b5a3-4bd9-8b4f-f2a4b57db541`. Media identity, remote data UUID, machine classification readback, human review and training admission have distinct counts. A native physical label is not a visual confirmation. The live review worker preserves uncertainty and the original four protected rows.

## Verification

```sh
python -m unittest discover -s tests -p test_episode_review.py
make check
```

Run the scaffold check with a practice engine that includes SafetyBox, its dependencies, and loopback access for self-test servers. Detailed private receipts contain family and failure-stage counts, gate reasons, source and review digests, and the exact round-trip count. This pipeline measures data admission, not policy completion on the public eight-case bank. No model training or official submission is part of the intake.

## Pilot results

The frozen expanded-native intake found 260 unique records. Its 95 successful teacher episodes yielded 2,791 verified windows across 49 scene groups. The learner export retained 2,638 distinct instruction/window examples and preserved the 153 duplicate occurrences as provenance. It indexed 146 failed training-parent episodes for critic/recovery and held 19 native records for manual review. The paired washer-tray development diagnostic adds one manual teacher and one diagnosis-only comparator failure. All eight held-out Project Sim cases were excluded. The teacher completed with a native score of 94.71. The comparator stopped at step 82 after reaching 163.5 N before target contact.

An independent Modal batch produced five positive trajectories and 150 action windows plus one failed nut placement. Re-rendering the rejected nut matched all 324 applied actions and native state hashes. The pads acquired the nut, lifted it 25.997 mm and exceeded the producer's 150 N threshold while lowering (151.310 N).

The operator has 97 distinct videos, including four failure replays. Two failures have identical applied commands on the same reset but different requested destinations and goal images. The private prelabel fixture contains 965 automatic timeline markers. The first 29 verified recordings have 14,291 video frames. The Encord transport status and a machine-readable index of the private artifacts are in the task's local handoff. Local intake metrics and machine classifications do not count as remote task creation or peer review.

## Custom agent form and activation

**Name** — Reality Check Native Episode Review

**Description** — Checks native practice evidence, writes machine-generated frame notes, and routes verified labels to human review.

**Endpoint** — https://vikkash27--reality-check-native-review-editor.us-east.modal.run/

The deployed endpoint supports the Encord editor test header and its signed `projectHash`, `dataHash`, `frame` POST. It verifies the Encord timestamp/signature, project ID, known data ID, frame range and private enrollment digest before using the Encord SDK. A successful write and origin-aware readback returns the live pathway name `Predictions ready`, which leads to `Review 1`. An editor invocation can display the message without moving its task. See [encord.md](encord.md) for the alternative targeted Encord Agents worker and human adjudication.

Encord catalog agent `428d379c-eabf-4b0b-966e-62bcbc7652a7` uses the URL above. Bind its dedicated Modal signing secret `reality-check-encord-review-webhook` through `RC_ENCORD_MODAL_SECRET`. This secret contains only `ENCORD_WEBHOOK_SECRET`. Independently set `RC_ENCORD_SDK_MODAL_SECRET` to the name of an authorized project service credential containing `ENCORD_SSH_KEY` when available. Both references resolve in the team’s `main` environment and require the expected key on deployment. The private `probe_signing` Modal function tests a bad signature (401) and a correctly signed unenrolled data ID (403) without touching any labels. An editor registration handshake alone does not verify signing. Keep the stage paused until an enrolled clip passes frame-level SDK write and readback.

```sh
modal deploy --env main -m data_pipeline.episode_review.editor_endpoint
modal run --env main -m data_pipeline.episode_review.editor_endpoint::enroll \
  --manifest "$REVIEW_MANIFEST" --enrollment "$ENROLLMENT" --media-root "$MEDIA_ROOT"
```

The private enrollment volume contains bound proposals and hashes. HTTP clients cannot add enrollments. Rerun the worker and reimport the separately attributed reviewer decision to produce an updated training export. Vikkash retains the official submission slot.
