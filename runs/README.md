# Run records

Use unique IDs such as `20261128_2130_goal_grid_s02`. Large checkpoints, datasets,
recordings and raw logs belong in ignored local storage or the team artifact
store. Keep deliberate, concise evidence summaries in Git.

Every experiment records:

- Task ID, owner and hypothesis.
- Git commit, config hash and runtime digest.
- Dataset/model revision and immutable export path.
- Seed/case bank, simulator settings and actual hardware.
- Start/end time, budget, throughput and cost estimate.
- Per-episode outcomes or their artifact path.
- Decision: promote, retain champion, reject, or gather specified evidence.

Use [the handoff template](../docs/team/HANDOFF_TEMPLATE.md). An export is ready
for evaluation only after all files and its manifest are complete.
