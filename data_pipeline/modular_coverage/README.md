# DATA-MOD-01: supplied 71-task coverage

Human owner: Teammate 3 (simulation/data); integration: Vikkash. Input code is
`f9b931eecc4407231d894b8780c8025e2bca1522`. Owned paths are this module and
`configs/modular_coverage/`. No organiser engine files are changed.

The user supplied `rc-modal.zip` (SHA256
`95d3234b8f72976a1f053ce317825b7287c0b8b4e396b1dcb039481489506244`).
`source_generator.py` and `source_profile.json` preserve its generator and widened
profile verbatim. Coverage preserves all task IDs, part lists, geometry, goals,
clutter and order. Added instruction templates support the requested wording split.
The source already validates: no spawn geometry relaxation was needed.

```sh
python -m data_pipeline.modular_coverage.generate --output configs/modular_coverage
python -m data_pipeline.modular_coverage.validate \
  --engine /absolute/path/to/imported-pack/engine \
  --pack configs/modular_coverage --reset \
  --report configs/modular_coverage/validation_native.json
python -m data_pipeline.modular_coverage.audit \
  --engine /absolute/path/to/imported-pack/engine \
  --bundle configs/modular_coverage \
  --report configs/modular_coverage/split_audit.json
```

Native validation needs the engine's NumPy/MuJoCo environment. No Docker,
rendering, policy execution or training occurs. The imported participant pack is
`60b22acaa2deda6b93b18d8af04e178f62a7c561` (archive SHA256 recorded in manifest).
Reports pin source code, generator, validator, engine files and generated packs.
71/71 definitions and 71/71 resets passed, rendering disabled, on the native Mac.
The first validation harness read the instruction from the wrong object; its
representative failure is retained, and the corrected run passed all 71.
This is a schema/reset gate, not placement performance or rendered-label evidence.

## Coverage and training boundaries

The authoritative supplied enumeration is 71: 7 tray, 3 bolt-hole with decoy,
3 standing-bolt tray, 3 nut-pocket with decoy, 1 washer-hole, 27 bolt/nut (unordered
and both orders), 3 bolt/bolt, 3 nut/nut, 18 part-tray/bolt-hole, 1 washer-then-bolt,
2 washer-on-standing-bolt. These are representative combinations, not every
possible Cartesian product. M33 onto M16 is excluded by the engine's fit check.

Mount **`configs/modular_coverage/packs/train_v1`** for training renders/demos.
Mount `packs/coverage` only for diagnostics/evaluation. Both use profile name
`eval` because that is the public engine's supported mounted-profile slot;
this team-authored profile is not the organiser's private evaluation profile.

Train-v1 has 51 tasks. Twenty tasks are held for named combinations: M24 nut
in its pocket, the M24-bolt/M36-nut pair, washer onto M24 bolt, M16 standing in
tray, and both ordered variants of the M16/M24 and M30/M36 bolt/nut pairs.
Exact task IDs/reasons are in `manifest.json`. All shorter/longer and conditional
nearer-the-tray templates are held; exactly 83 of 415 templates (20%) are held.
For tasks without those phrases, a fifth general template is held. The widened
train profile has three rooms; public-profile training rejects actual office
room draws before resetting, because the public profile itself has four rooms.

`manifest.json` reserves existing evaluation banks, pressure seeds, composition
range 30000–39999, all public-practice seeds 0–999, final bank 1000–1031 and new
900000–900199. Validation uses separate seeds 8000000–8000070. No reserved
held-out seed was consumed. The split audit selected 2,550 *metadata-only* pilot
parents, found zero reserved seeds or office scenes, and rejected every held task.
`parents_pilot.jsonl` is a concrete planned manifest, not generated image data.

## Modal consumer interface

```python
from data_pipeline.modular_coverage.selection import training_parents
parents = training_parents(
    bundle="configs/modular_coverage", engine="/app/engine",
    task_id="ours_tray_b16", profile="eval", count=25, offset=0,
)
# Mount packs/train_v1, then env.reset(row['seed'], {'profile': row['profile']}).
# Carry parent_id, split, source_manifest_sha256 and source_pack_sha256 into
# every frame, goal view, augmentation, demonstration and trajectory window.
# Next shard: offset = parents[-1]['raw_seed_offset'] + 1
```

Each call is bounded to its task/profile's 10,000-seed band. Office rejection
means a public shard can consume more raw seeds than the 25 accepted parents;
never advance offsets by the accepted count. Repeated calls with identical inputs
return identical parents. Both profiles must use the training pack to filter
instruction pools. Pairings, scenes and acceptance must not be selected by
observed policy success. Large rendered artifacts belong on Modal volumes.

The plan's clutter/decoy/recovery/arm-state shares are sampling targets, not
properties guaranteed by these task definitions. The source pack has six explicit
decoy tasks; 30% decoy scenes and recovery scenes need a separate measured sampler.
Final-stage wider training still excludes reserved evaluation seeds.

## Demo recorder follow-up

`recorder.record_parent(bundle, engine, parent, output, max_steps=1200)` is ready
for a **bounded Modal smoke pilot**, not a 3,000-episode launch. Set
`RC_SAFETY_STOP=enforce`. It rejects stale parent metadata and an engine whose
source hashes differ from the native validated pack. Every attempted parent gets
an immutable `episode.json`, including unsupported scenes and failed attempts.
It saves measured state before each action, requested increments, actual
post-action commanded targets, exact applied target increments and state hashes.
It replays successful attempts on a fresh engine with rendering enabled, verifies
every state/action boundary, and saves three current/three goal RGB PNG streams.
Only successful, replay-verified episodes without a protective stop are admitted.
The agreed `rc-teacher-v1` format is consumed by the training/runtime workstream;
LeRobot export is owned there. It exports absolute commanded targets, with exact
increment history retained as metadata. No measured-state subtraction is used.

The reused privileged teachers have only **21/71 potential static routes**,
including **15/51 train-v1 tasks**, and require lying bolts/flat nuts. Static
routing does not establish new-pack success. `teacher_support.json` records
historical evidence and gaps. M24/M30 insertion, washer skills, standing tray,
start-pose/recovery strategies and broader pair sequencing remain unqualified.
Three synthetic contract tests pass (command clipping/speed scaling with measured
lag, success/replay/stop admission and bad history rejection). These tests generate
no physics scenes or training data. No new-pack demonstration has been measured;
run the first actual attempt and converter readback on Modal after Step 1 starts.
