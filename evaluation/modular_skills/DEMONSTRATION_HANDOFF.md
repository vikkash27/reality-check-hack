# F training teacher handoff

Use the corrected exact-geometry teacher for approved `train_v1` demonstration parents. F retains ownership of recorder revisions, collection volume, split certification and dataset export. Teacher outputs are six joint increments and one absolute gripper opening per physics step. The recorder remains responsible for the applied commands, replay verification and success-only admission.

The teacher binds each parent to F's canonical selector and validates the actual simulator task, seed, room and training phrase. The authored held-out combinations and reserved seeds cannot enter this adapter. Both fresh confirmation seeds also sit outside every training seed band. Use one active teacher per worker process since the exact sensor adapter temporarily binds evaluator-side perception functions.

## Reconstruct the frozen source

The tested source is Core commit `40a145350771da3d3dfbfc56b4566348c97f80a4` with the carried release kinematics from `c11228afb56e525935cc41873a57bb8172a947c1`. A clean reconstruction was verified against every source file in the receipt. `GENERIC_REPO`, `SOURCE` and `PACK` are absolute paths. `SOURCE` is an empty output directory.

```sh
git -C "$GENERIC_REPO" archive 40a145350771da3d3dfbfc56b4566348c97f80a4 \
  evaluation/challengers/modular_scripted | tar -x -C "$SOURCE"
git -C "$GENERIC_REPO" show c11228afb56e525935cc41873a57bb8172a947c1:kinematics.py \
  > "$SOURCE/kinematics.py"
```

Load F's authored `packs/train_v1`, select the parent with its existing `training_parents` helper and reset the environment with organiser safety enforced. Use the existing recorder entry point after constructing the teacher.

```python
from evaluation.modular_skills.training_exact_teacher import ExactTrainingTeacher

teacher = ExactTrainingTeacher(
    env,
    parent,
    bundle=bundle,
    pack=pack,
    source=source,
    source_sha256=teacher_receipt["source_sha256"],
)
rows, outcome, target, state_hash = record_trace(env, obs, teacher, schema, 1200)
```

Mount the adapter and `exact_pose_diagnostic.py` beside the recorder's Python path. Load `teacher_receipt` from [the source receipt](evidence/physics-qualified-20261129/teacher-source.json). Preserve the fingerprint `636383a2ee46cf9555d61090b7a034a6328c3f4ae2f36b91f503cf750946588f` in collection metadata. The smoke produced two successful rollouts from three canonical train parents. The M33 washer tray finished in 272 steps at precision 1.0 and the M30 pocket in 294 steps at precision 0.629139. All three passed the seven-value recorder contract. Fifteen negative admission checks rejected old evaluation seeds, both disjoint confirmation seeds, a held-out task and a held-out split. [Smoke and exact inputs](evidence/physics-qualified-20261129/train-teacher-smoke.json).

## Execution evidence

The fixed debug bank contains 20 distinct authored held-out combinations, each at seed 900000. Portable replays reproduced 0/20 for the baseline, 12/20 for full-path transport and 15/20 for the combined transport and nut-flat correction. All three runs matched the same 20 reset state hashes. Each receipt records the source files, evaluator hash, scorer precision and steps, force, phase, stop command and watchdog for every case. The receipts contain summary measurements only and remain outside training inputs. [Baseline](evidence/physics-qualified-20261129/baseline.json) · [12/20 receipt](evidence/physics-qualified-20261129/full-path.json) · [15/20 receipt](evidence/physics-qualified-20261129/combined.json) · [SHA-256 manifest](evidence/physics-qualified-20261129/SHA256SUMS).

The exact diagnostic supplies privileged simulator geometry only inside the evaluator. The separate disjoint qualifications scored 4/20 held-out with 2/8 public on historical9 and 4/20 with 3/8 public on the combined source. Both fell short of the 9/20 and 6/8 gates. The teacher is available for eligible simulator demonstrations. These runs carry no sensor-only release qualification. [Locked fresh outcome and cause hashes](evidence/fresh-oracle-gate-20261129/SHA256SUMS).
