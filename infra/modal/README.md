# Modal compute workstream

**Human owner:** Vikkash. **Agent:** RT-03, with the other workstream owners.
No Modal app or paid GPU job has been created by this scaffold.

## First deliverables

1. Confirm credits and concurrency quota through the team's account.
2. Pin the runtime from `docs/competition/runtime/release.json`.
3. Run a measured training pilot, an independent evaluator and a data worker.
4. Keep shared inputs read-only and every output path unique. Record revisions,
   hardware, elapsed time, throughput and cost estimates.
5. Support resume and complete checkpoint exports after client disconnects.

Implement and validate the native engine/policy/runner process arrangement for
GPU workers; do not assume Docker-in-Docker GPU support. Retain an exact
judged-image practice gate separately. Verify EGL and measure the full request
path on intended hardware.

Scale evaluation/data workers and justified training branches after measuring
memory and throughput. Twenty to fifty agent sessions do not imply that many
GPU jobs. Dispatch within agreed allocations and stop completed/weak hypotheses.

Credentials belong in provider secret storage. Add actual launch, status and
resume commands here when verified.
