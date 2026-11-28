# Encord review of development clips and fixture failures

## Automatic first pass for the blind development clips

The separate development-v2 batch contains four fresh clips. The Encord project routes them through **Development clip pre-label** into **Review 1**. A reviewer can approve the draft or send it back to **Annotate 1** for correction. [Live Encord workflow](https://app.encord.com/projects/view/56cf9a2a-b5a3-4bd9-8b4f-f2a4b57db541/workflow)

Open a clip in **Review 1** and inspect the `Frame ·` classifications on the timeline. Each marker sits at the last sampled frame of an observation window. Its observation note records the proposed events, inclusive frame intervals, source steps, cameras, confidence and model. Multiple proposals can share a marker. Use the surrounding frames to locate the actual transition and check visibility before accepting a placement or failure.

The worker runs on demand for the four enrolled data units. It takes the goal image and 16 sampled wrist/left/right views per clip. To reproduce inference, use an authenticated Codex CLI with GPT-6.2 Sol, Python with OpenCV and Pillow, and a new output directory. To deliver a frozen prediction revision, use Python 3.12 with `encord==0.2.3` and `encord-agents==0.2.12` plus an Encord SDK identity for this project.

```sh
review_artifacts=.local/encord-review
python -m evaluation.encord_review.prelabel_video \
    --packet "$review_artifacts/development-v2/upload" \
    --output "$review_artifacts/auto-predictions/reproduction"

# Verify and deliver the frozen v1 batch. ENCORD_SSH_KEY_FILE points to the SDK key.
python -m evaluation.encord_review.encord_agent \
    --media-root "$review_artifacts/development-v2/upload" \
    --predictions "$review_artifacts/auto-predictions/v1/predictions.json" \
    --enrollment "$review_artifacts/auto-predictions/v1/enrollment.json" --apply
```

The enrollment ties each source SHA-256 to its Encord data ID and the human review pathway. Keep predictions, adjudicated labels and scorer outcomes distinct when evaluating a policy.

## Original fixture review packet

Encord fits between closed-loop evaluation and collection of corrective demonstrations. A reviewer can mark the first visible change in the wrist and side cameras, compare it with a successful run, and return the source step and confidence to the controls or data owner. The official scorer establishes the outcome. The human label establishes what can be seen in the public observations. Both failure clips and their controls remain evaluation material.

## Queue

All times are simulation time. Each MP4 shows wrist, left and right at their original 640×360 resolution. The header gives the last policy observation step. Each video frame at 20 fps maps to one 50 ms control step, with the latest synchronous triplet held between policy calls. Source steps below use zero-based indexing. Full episodes and per-clip CSV mappings are in `.local/encord-review/v1/clips/`.

| Failure and comparison | Where to look | Physical observation to explain |
|---|---|---|
| Seed 3, `fixture-full-v3-dev-003`. Compare seed 2, `fixture-full-v3-dev-002`. | Inspect reobservation through the second lift, steps 294–504 (14.7–25.2 s). Compare the first lift, steps 90–150, and insertion, 636–726. | The small bolt first rose 30 mm by step 129. After the lay-flat manoeuvre, the large bolt first crossed 30 mm at step 484. The wrong-bore violation began at 686. Identify which camera first distinguishes the bolt selected for the second grasp. |
| Seed 71, `fixture-full-v3-fresh-071`. Compare seed 69, `fixture-full-v3-fresh-069`. | Inspect the seated nut during the bolt carry and lay-flat, steps 416–560 (20.8–28.0 s). Compare the prior nut release at 200–256. | The nut first met its predicate at 235. It lost the predicate at step 473, between policy observations 470 and 476, and stayed unmet. It ended 6.73 mm away. Identify whether contact or movement is visible, and mark the interval uncertain when the part is occluded. |

The successful companions are the closest numerical seeds in the same archive with the same task order. The seed-69 instruction exactly matches seed 71. Control geometries differ between seeds. Seed 2 scores 76.50, seed 69 scores 75.38, seed 3 scores zero, and seed 71 scores 9.57. All four captures matched the archived initial state, action SHA-256, step count, instruction, terminal goals, score and success. Two additional read-only evaluator passes matched both failure hashes and saved per-step scorer traces. The original development and fresh archives used different frozen versions of two fixture files.

## Annotation and handoff

1. Open the four named videos under an Encord Annotate dataset, attach the dataset to a review project, and use frame-level event classifications. If comparing locally, use a frame-stepping player and the sidecar CSV. Use the clip filename stem as the stable source identifier. Encord supports video datasets and per-video custom metadata. [Encord import and metadata documentation](https://docs.encord.com/sdk-documentation/datasets-sdk/sdk-client-metadata)
2. Use the proposed windows in `clips.json` as review starting points. Select the first visible event, identify the cameras used, and set `assessment` to visible, contradicted, or occluded/uncertain. Record the inclusive video-frame interval. Map its first visible frame back through the CSV's source observation step. When no transition can be seen, use a null source step and explain why. Compare controls by policy phase; their frame numbers differ.
3. Preserve the source cohort, reviewer, clip ID, and any remote project ID/export revision with each label. The local normalized return format is `review_label.schema.json`. An actual Encord ontology/export needs its own generated IDs. The four queue entries are pending human review. No project IDs, uploaded videos or reviewed annotations were created.
4. Use confirmed event types to collect new development scenes, for example a second grasp among two bolts or a bolt lay-flat beside an already seated nut. Keep the original fresh evaluation clips and all review derivatives out of fitting. Check repairs on separate seeds.

The team board calls the CLI “Mervin.” None of `mervin`, `merlin`, `encord-cli` or `encord-agents` was on the capture machine's PATH. Encord publicly documents **Merlin** via MCP. No hackathon-specific Mervin executable or remote project was verified. [Encord's Merlin announcement](https://encord.com/blog/merlin-encord-mcp-agentic-intelligence/)

## Reproduction

The collection used input commit `62c8f261b172b622ba7a3f4ead074246f87986cc`, the official local practice engine (MuJoCo 4.0.1, CGL), and the existing fixture benchmark's actual policy calls. The slot supplied to the policy contains only the public packet. JPEGs were captured before calling the real policy. The archived source manifests are under `evaluation/challengers/fixture/evidence/full-v3-{requested,fresh}.json`. Their checked frozen sources remain locally under `.local/encord-review/v1/frozen/{requested,fresh}`. The four clip checksums and archive hashes are in `clips.json`. The captured source-check pixels and scorer rows are in `verification.json`.

Use the engine Python environment, project OpenCV runtime and original calibration weight directory. Set `REVIEW_ROOT` to the existing artifact root and `KAZY_WEIGHTS` to the frozen calibration directory. PyAV 16.1.0, Pillow and libx264 generate the videos. Each output directory must be new.

```sh
for seed in 2 3 69 71; do
  cohort=requested
  if [ "$seed" -ge 64 ]; then cohort=fresh; fi
  python -m evaluation.encord_review.capture --seed "$seed" \
    --staged "$REVIEW_ROOT/frozen/$cohort" --weights "$KAZY_WEIGHTS" --output "/tmp/fixture-review-replay/raw/$seed"
done
python -m evaluation.encord_review.pack --raw /tmp/fixture-review-replay/raw --out /tmp/fixture-review-replay/clips
```

For per-step evaluator evidence, repeat the capture for seeds 3 and 71 with `--scorer-only` and a fresh destination. The two original traces are in `.local/encord-review/v1/scorer/{3,71}/score.csv`. No simulator server or remote service is required.
