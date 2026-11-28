# Learning workstream

**Human owner:** Teammate 2. **Agents:** ML-01, ML-02, ML-03.
See [roles](../docs/team/ROLES.md).

Implement FLUX.3 Action adaptation, training, resumable checkpoints and complete
inference exports. Runtime owns the competition wrapper; learning implements
`policy/backends/flux.py` against `policy/backends/base.py`.

## First deliverables

1. Verify the BFL new-embodiment recipe and pinned-image compatibility.
2. Agree state/action/camera preprocessing with DATA-01. The real dataset stores
   absolute targets; our backend returns event increments.
3. Inspect a complete batch: timestamps, gripper convention, source split and
   actual goal availability.
4. Run full backward updates using the intended trainable components, optimizer,
   batch and resolution. Record peak memory and throughput.
5. Export a checkpoint the separate evaluator reloads entirely by local path.

Record configuration, normalisation, dataset revision and code revision. Write
exports atomically to unique locations; evaluators consume complete immutable
snapshots. Keep a continuing baseline and evidence-backed challengers.

The overnight experiments include recovery data, goals, resolution, chunking
and a bounded world-model critic after the main path works. No trainer is
implemented here yet; document real commands as they are exercised.
