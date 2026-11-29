# Matched closed-loop coverage

The harness runs the 71 team-authored tasks on the pinned organiser engine. Each task runs seeds 900000–900007 at the widened `eval` profile with enforced safety and a 1,200-step cap. These seeds are reserved by the coverage manifest. The public gate uses the two engine defaults, the organiser `public` profile, and seeds 900000–900003 for both tasks.

## Run

Use the native Python environment with the organiser engine dependencies. Set `ENGINE` to the imported contestant pack's `engine` directory. The harness checks the published pack revision, reference hashes and validated engine files. Choose fresh output directories.

```sh
python -m evaluation.modular_skills.coverage \
  --engine "$ENGINE" \
  --expert data_pipeline.modular_coverage.teacher_adapter:ExistingTeachers \
  --workers 2 --out /tmp/coverage-baseline

python -m evaluation.modular_skills.coverage \
  --engine "$ENGINE" \
  --expert data_pipeline.modular_coverage.expert:SimulatorTruthExpert \
  --expert-source /tmp/frozen-source --controller-revision "$EXPERT_REVISION" \
  --workers 2 --out /tmp/coverage-candidate

python -m evaluation.modular_skills.coverage_compare \
  /tmp/coverage-baseline /tmp/coverage-candidate --out /tmp/coverage-pairs.json
```

The expert source can be reconstructed in a fresh directory with `git archive "$EXPERT_REVISION" data_pipeline | tar -xf - -C /tmp/frozen-source`. Its entry point receives simulator state. It is an offline data-generation reference.

Run a deployable source export in its own process with the official SDK installed or supplied via `--sdk-path`. An optional `--policy-python` selects a local interpreter with the entrant dependencies. On native macOS the parent needs an accessible CoreGraphics context for three-view rendering.

```sh
python -m evaluation.modular_skills.coverage --panel public \
  --engine "$ENGINE" --policy "$EXPORT" --weights "$MODEL_SNAPSHOT" \
  --controller-revision "$POLICY_REVISION" --sdk-path "$ENGINE/../starter/rc_sdk" \
  --workers 2 --out /tmp/public-candidate
```

Omit `--panel public` for the authored matrix. Use repeated `--task` and `--seeds` for targeted comparisons. Compare a deliberate subset with `coverage_compare --subset`. Both export modes use measurement in a local source runtime. The public entrant gate requires all eight successes with finish precision at least 0.90 and strictly fewer than 400 applied physics steps. Exit 1 reports at least one runtime error. Exit 2 reports a failed eligible public gate.

The entrant process receives the instruction, three current and three goal RGB views, measured proprioception, schema version, step and an anonymous episode ID. Public calls also include the official public task ID. Authored calls omit the authored task ID. Pack, state hashes, goals, force limits, scores and controller traces stay in the evaluator. Local process isolation blocks accidental imports of evaluator state. The process shares the host filesystem, so run only trusted exports. This CLI measures the local transport and evaluator physics. Official HTTP warmup, memory, platform and submission qualification require the organiser runtime checks.

## Evidence

- `run.json` records exact source and weight fingerprints, pack and engine identity and planned cases.
- `episodes.jsonl` records every case as it finishes, including early exits, runtime errors, unsupported scenes and failed rollouts.
- `summary.json` gives per-task success over all attempts and over supported cases. Supported means the controller loaded and accepted the reset. A deployed policy that acts but has no suitable skill appears as a failed attempt. Precision uses successful cases only. The report gives separate physical-step means over applied rollouts and successful outcomes and supplies the denominator for each.
- Pairing verifies physics reset hash, room, instruction and actual target variants. Observation-only pairs also require a match of all six reset JPEG hashes. Comparisons report status transitions and precision and step deltas with their matched denominators.
