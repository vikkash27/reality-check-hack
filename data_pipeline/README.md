# Simulation and data workstream

**Human owner:** Teammate 3. **Agents:** DATA-01, DATA-02, DATA-03.
Read [roles](../docs/team/ROLES.md) and [the pack update](../docs/PACK_UPDATE.md).

## First deliverables

1. Pin and inspect `w3joe/reality-check-dataset`, revision `v3.0`. The pack
   describes 93 real-cell episodes with human demonstrations and policy rollouts;
   do not assume every episode is a successful demonstration.
2. Audit complete episodes for camera mapping, timestamps, state/action alignment,
   gripper convention, quality and available success/goal information.
3. With ML-01, verify conversion from absolute next joint targets to the agreed
   event command representation. Differencing measured joints is not evidence of
   the actual command. Check initial targets, continuity, cadence and outliers.
4. Split source episodes/scenarios before augmentation; descendants inherit the
   source split.
5. Generate and replay one successful simulator trajectory before scaling.

## Overnight output

Create coverage-balanced successful trajectories and corrective recoveries.
Track attempted and accepted counts by scenario family. Use coherent native
randomisation first; additional BFL/Cosmos variants need timing/geometry checks.

Raw datasets and media stay outside Git. Check in manifests, schemas, converters
and small audit summaries. Hand learning the revision, splits, action convention,
camera map and verified examples. Ingestion and generation are implementation
tasks; add tested commands here as they land.
