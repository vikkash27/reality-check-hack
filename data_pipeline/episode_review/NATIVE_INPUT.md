# Native recording intake

Pass a completed expanded-native producer shard or a directory containing several shards to `python -m data_pipeline.episode_review --native-root SHARDS --out REVIEW`. The producer publishes its report and manifest after native recording and replay. The intake also recognises archived DEX-17 directories with the sibling `assets` and `panel` directories and `replay-v1.json`. That panel explicitly reserves its seeds for held-out transfer evaluation.

To resolve a learner window, start at the batch manifest’s `sources.native_root`, append the episode’s `source.shard`, then append the window’s `file`. Each window has 16 applied commands, the measured pre-action state, and three current and three goal RGB images. The wrist, left and right cameras share one native frame. `time_from_reset_s` is derived from the recorded frame rate. Producer camera capture and wall-clock times are unknown. The full trajectory retains all measured state and applied action rows. Some failures have no recorded images. Use their failure label only in a learner that supports the available inputs.

The expanded-native teacher plans with privileged simulator state. The manifest retains this source identity, its code hashes and the native evidence used for review. Review-only diagnostics and teacher inputs belong outside the deployed model’s observations. The `critic_recovery` gate identifies a rejected outcome for a critic or a separately audited recovery target. The failed action sequence itself has no positive imitation target.

## Future Project Sim and Isaac geometry

For an expanded-native shard that uses substituted geometry, the recorder must include `asset_provenance.assets` in both the episode and matching report entry. Declare each changed part even when its public kit ID is unchanged. Each entry carries the recorded scene’s `part_id`, the upstream generator’s `generator`, `version` and `upstream_revision`, and the two following file references.

| Reference | Producer artifact |
| --- | --- |
| `mesh` | Shard-relative `file` and `sha256` for the geometry supplied to native MuJoCo. |
| `collision` | Shard-relative `file` and `sha256` for a JSON witness exported from the compiled native scene. |

The witness records `physics` as `native_mujoco`, the `reset_hash`, `trajectory_sha256`, `part_id`, `mesh_sha256` and an array of active collision `geoms`. Each geom records its native `name`, `type`, `contype` and `conaffinity`. The intake checks both artifact digests, the witness bindings and active collision masks. A producer must read these fields from the actual compiled model at capture or replay. A separate renderer or asset generator supplies no native score, contact or applied label.

Current stock expanded-native shards reference the organiser's kit by part ID and pack revision. Existing DEX-17 rows use their original asset inventory, actual OBJ digests, measured collider counts and native replay report. Incomplete native or variant provenance routes an otherwise eligible development row to manual review.

## Render a private review wave

Use a completed review batch and an empty private output directory. The renderer requires FFmpeg with libx264, FFprobe, NumPy and Pillow. A retry with the same inputs reuses completed files and verifies their digests.

```sh
python -m data_pipeline.episode_review.media \
  --manifest PRIVATE_REVIEW/batches/BATCH_HASH/manifest.json \
  --out PRIVATE_MEDIA/wave01 --workers 4
```

For the next batch, add `--exclude-inventory PRIVATE_MEDIA/wave01/inventory.json` and select a new output directory. Repeat the option for additional earlier waves. The renderer checks the source journal, windows and JPEGs, the seven-channel action digest, the MP4 frame count, frame rate and duration, and a complete decode. The inventory publishes each finished clip only after its mapping and video have been written. Its episode, action and MP4 digests identify a single video. Every sampled frame appears with the observation's source time and how long it is held. If a reacquisition was recorded only from the retry onward, the initial reset image is held up to the first available sample. Reviewers can locate those gaps in the per-video mapping.

Original images and training windows remain available through `source_root`, the shard and the source window names in each video's JSON. The six-view composite, goal labels and held-frame annotations are presentation aids.
