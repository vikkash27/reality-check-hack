# Carry and release supervision

This protocol compares two continuations of the original 417,298-parameter direct policy. Each begins from the same trained B200 checkpoint, which originated from team random initialization. The production network emits six commanded-target joint increments and an absolute gripper opening per row. The teacher, geometric measurements and phase annotations are offline data sources.

The planned arms each run 600 updates of 128 sampled observations. The repair replaces exactly 10% of generic draws with real observations less than 16 ticks from the end of successful simulation demonstrations. Masked prefixes contribute losses only on actual applied commands. The generic compact images retain their original resize pipeline. The added images are reduced to 40 × 24 from the 96 × 54 spatial staging set. This resampling is an additional difference for the newly admitted observations.

Run from this checkout with the published spatial data directory on the team's existing private Modal volume and the pinned original policy source. The local output directory must be new.

```bash
python training/pure_carry/launch_compact.py \
  /path/to/pure-vla/training/pure_vla/model.py \
  runs/pure-spatial-24395d6b7fef/data \
  .local/pure-vla-dev/compact-terminal-v2
```

The launcher verifies the hosted manifest before reserving a B200. The trainer checks the original dataset digest, every spatial parent file, and the parent checkpoint. It downloads the two real resulting checkpoints, their hashes and the training report. Physical and deployment evidence belongs to the corresponding exact checkpoint. See the [team handoff](../../docs/team/LEARNED_WEIGHTS_HANDOFF.md).

The all-300 continuation was superseded by the requested fresh no-washer fit. The B200 sandbox recorded no completed optimizer step or saved checkpoint before its reservation was freed. The earlier 3a0d10f0 comparison remains the measured all-family control. The [carry audit](evidence/carry_audit.json) and [target-based split](evidence/no_washer_split.json) support the subsequent spatial fit.
