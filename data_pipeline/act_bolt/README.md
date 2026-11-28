# DEX-12 bolt ACT data

The private release contains the 101 selected bolt training parents and all four explicitly designated bolt validation parents from scale-public v1 index `71cd7d2ebd87ca251868572531126a94360fcae76ddce4dae35bb20819a76077`. Its manifest lists the original shard, journal, initial-state and exported-file SHA-256 values. The [published manifest](evidence/manifest.json) hashes 218 files. Its SHA-256 is the directory name on `reality-check-flux3-pilot`.

```text
datasets/act-bolt-v1/328b1e53fc911c77afd38cdc4b3d067e8ea899b7f8ef49f7e287db4f2b49d4f3
```

| Split | Parents | 20 Hz rows | Fresh decisions | Complete 8-command windows |
|---|---:|---:|---:|---:|
| Train | 101 | 24,298 | 4,046 | 3,942 |
| Validation | 4 | 981 | 165 | 161 |

Train and validation have zero overlapping parent IDs, seeds, initial physics hashes, or journal digests. No current JPEG is byte-identical across splits, and no goal JPEG is byte-identical across splits.

## Read a training example

Mount Modal volume `reality-check-flux3-pilot` and set `release` to its `datasets/act-bolt-v1/<manifest SHA-256>` directory. Open one split at a time.

```python
from pathlib import Path
from data_pipeline.act_bolt.dataset import DecisionDataset

release = Path("/volume/datasets/act-bolt-v1/328b1e53fc911c77afd38cdc4b3d067e8ea899b7f8ef49f7e287db4f2b49d4f3")

train = DecisionDataset(release / "lerobot/train", horizon=8)
sample = train[0]
# float32 CHW [0,1], ordered by named wrist, left and right features
wrist = sample["observation.images.wrist"]
state = sample["observation.state"]   # (7,)
action = sample["action"]             # (8, 7)
```

Use `goals=True` to include the three public goal views in the sample. The wrapper returns only model inputs, labels and the padding mask. Fit normalization on training data. The validation directory carries the same training statistics.

The underlying LeRobot v3 tables contain one row per physical 20 Hz step. A policy decision at step `t` observes the state and JPEGs immediately before applying command `t`. On intermediate rows `camera_step` points back to the last capture and `camera_fresh` is false. Use the wrapper for ACT training. Unfiltered row sampling would pair stale pictures with later states. Every returned chunk ends within its parent and contains only original applied commands.

## Simple tar interface

`raw/{train,validation}/{seed}.tar` contains these top-level members.

| Member | Contents |
|---|---|
| `episode.json` | Parent, seed, split, instruction, step count and source identity |
| `trajectory.npz` | `state[T,7]` and `action[T,7]` float32, `call_step[C]` int32, `phase[C]` Unicode |
| `{t}-{wrist,left,right}.jpg` | Three original 640 × 360 participant JPEGs at every recorded decision step |
| `goal-{wrist,left,right}.jpg` | The three original goal JPEGs from that episode |

For call index `i`, take `t = call_step[i]`, the JPEGs named for `t`, `state[t]`, and `action[t:t+K]` when `t+K <= T`. Six joint positions precede measured gripper opening in the state. The first six action channels are increments to the commanded joint target in radians. The seventh is the absolute gripper command in [0,1]. The converter verifies the recorded float64 increments against every successive target difference and the gripper against the requested absolute command before float32 export.

Phase is the teacher's diagnostic **after it issued the chunk** at that call. Use it to group or review examples. The training wrapper excludes phase, step, seed, hashes and outcomes. Camera bytes come directly from the participant packet, with standard JFIF headers. JPEG metadata, reset identities and cross-split exact-image matches are checked during conversion.

## Reproduce on a private CPU volume

```sh
python -m data_pipeline.act_bolt.launch prepare
python -m data_pipeline.act_bolt.launch publish
python -m data_pipeline.act_bolt.launch verify --revision <published-manifest-sha256>
```

The launcher runs the participant v13 image by immutable digest with network access disabled inside the sandbox. It requires an authenticated local Modal client. Preparation checks the frozen index digest before selecting parents, opens only the referenced public shards, and validates hashes and archive membership. Publication embeds the wire JPEGs losslessly in Parquet and checks all columns after reading each file back. A fresh sandbox verifies every published checksum and uses LeRobot 0.7.0 to compare the first and last complete chunk of every parent with its raw archive. It also runs an untrained Hugging Face ACT forward pass as an input compatibility test.

For the exact simulator replay, use the frozen index's first shard, extract the original `23681000.tar` into a scratch directory, and run the following with the pinned pack and its MuJoCo environment.

```sh
RC_SAFETY_STOP=enforce RC_ENGINE_DIR=/path/to/contestant-pack/engine python -m data_pipeline.act_bolt.replay /scratch/23681000 /path/to/raw/train/23681000.tar
```

The replay checks every measured state, applied increment, gripper command, physics hash, terminal outcome and fresh encoded JPEG against the exported reference parent.

## Verified handoff

DEX-12 data owner, Teammate 3 simulation/data, core lane. The starting integration commit was `75ad4f5`. Revision `2fd00a2` contains the source used for the publication. The private image reader checked all 218 file hashes and compared 210 first/last windows across all 105 parents, including six decoded camera tensors, state, and eight successive action labels. A three-camera ACT training forward pass consumed the batch and returned a finite loss. The reference simulator replay matched all 249 physics hashes and applied actions and reproduced every fresh JPEG byte. No policies were trained or scored in this data task. [LeRobot and ACT readback](evidence/readback.json) · [Simulator replay](evidence/replay.json) · [CPU metering](evidence/compute.json)

`make check` under the pinned engine environment ran 294 tests with 16 skips. The training owner can use this immutable release for model fitting and the four development parents for validation.
