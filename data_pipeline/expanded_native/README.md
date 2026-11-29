# Expanded native demonstration curriculum

The [v2 handoff](HANDOFF_V2.md) records the completed thin-washer, leaning-bolt,
ordered-assembly and policy-correction releases. The [no-washer learner guide](NO_WASHER.md)
provides the separate common/medium/hard training selection and volume paths.

DATA-02, simulation/data lane. The collector uses the participant pack at
`60b22acaa2deda6b93b18d8af04e178f62a7c561`, its native MuJoCo scorer and
three public camera roles. The original scale-public training and development
memberships are independent immutable inputs to the exclusion audit.

## Training inputs

The new bank is train-only. Combine its manifest directory with an existing
independent train and validation source. The six tensors carry wrist, left,
right and their goal views at 192 × 108. The seven-channel state is measured
before the first labelled step. Each target holds 16 native commanded-target
increments plus absolute gripper opening at 20 Hz. Instruction text, the frame
index and the parent grouping accompany every window. Use the six views,
measured state and instruction as policy inputs.

Scene `21860401` uses identical starting images, proprioception and physics
for four executions. The goals request the M30 nut in its matching pocket,
the M16 bolt in its bore, the M33 washer in the tray, or the M33 washer over
the M24 bore. All four completed. The two washer instructions share the pickup
and first differ at step 266. The other pairings change the initial motion.
The full trajectories record proposed and applied commands. Training labels use the applied increments.

The mixed collector admits each successful attempt after a bilateral pinch
and at least 25 mm of measured lift, settled released scoring for the required
native hold, no protective stop, at most 4 mm of non-target displacement and
a native force reading at most 150 N even at a 5 ms substep. The edge-nut
teacher witnesses both the preparatory and final lifts. Retrying a failed
grasp keeps the original physics state, re-observes the part and journals the
full trajectory. A recovered example begins at the retry. The six deliberate
washer recovery exercises issue an open gripper during the first closure.
Failures and discarded actions stay in the diagnostic journals.

The assembly teacher uses the stock fit checks and scorer. A compatible
washer on a standing bolt preserves the bolt and the nut distractor. The
ordered washer-before-bolt attempts in both compatible sizes supplied zero
accepted windows. Their failure journals record the attempted stages.

## Reproduction

Use the imported pack, NumPy, Pillow and the native MuJoCo environment.
OpenCV and the pinned RGB teacher files are also required for the optional
independent-nut selection adapter. Keep external source and calibration
files in explicit paths. Set these variables before launching.

```sh
export RC_ENGINE_DIR=/path/to/pinned/pack/engine
export RC_SAFETY_STOP=enforce
python -m unittest data_pipeline.expanded_native.test_mixed data_pipeline.expanded_native.test_nut
python -m data_pipeline.expanded_native.collect --family mixed --seeds 21860401 \
  --out /path/to/new/mixed-shard --validation /path/to/frozen/stock-with-validation
```

To collect on the team’s private Modal CPU allocation, write a JSON plan
with one job per family and explicit seeds. The launcher verifies the native
renderer, snapshots source files and input identities, and returns remote
archive and receipt digests. Each job publishes to its own content address.
The verified OSMesa renderer uses software rendering on the CPU.

```sh
python -m data_pipeline.expanded_native.cloud launch --engine-dir "$RC_ENGINE_DIR" \
  --plan /path/to/plan.json --out /path/to/new/launch --workers 4
python -m data_pipeline.expanded_native.cloud readback datasets/expanded-native/v1/receipts/DIGEST.json \
  --out /path/to/new/readback
```

The collector refuses the mixed held-out seed band `21860600–21860623`.
The mixed curriculum also reserves M36-on-edge pocket placement and
M30-leaning bore insertion. The release command compares episode IDs and
available reset hashes against the frozen scale-public index and any supplied
held-out manifests. It rejects duplicate scene groups across input shards.
Scorecard and confirmation manifests provide seed IDs. Moondream manifests
provide seed IDs and native reset hashes. No held-out scene is instantiated
by the release script.

```sh
python -m data_pipeline.expanded_native.release --out /path/to/new/train \
  --validation /path/to/frozen/stock-with-validation \
  --frozen-index /path/to/frozen/scale-public/v1/index.json \
  --held-out /path/to/held-out-suite.json /path/to/verified/shard
python -m data_pipeline.expanded_native.cloud publish-release /path/to/new/train
```

Native replay compares every requested action against its executed row,
measured pre-action state and post-step physics hash. Each admitted window
is checked against the replay journal through the existing loaders. GPU
training and student control measurements are separate workstreams.
