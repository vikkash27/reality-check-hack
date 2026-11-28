# Evaluation workstream

**Human owner:** Teammate 4. **Agents:** EVAL-01, EVAL-02, EVAL-03.

Own comparisons, failure diagnosis and promotion evidence. Use the official
public engine/scorer through [practice](../docs/PRACTICE_LOCAL.md). Distinguish
native development, exact image-based practice, diagnostic compositions and
official leaderboard results.

## First deliverables

1. Run one public episode and save result, code/model/runtime revisions and seed.
   A hold-policy run proves the loop, not manipulation success.
2. Define an eight-episode quick screen, four seeds per public task.
3. Define 64 paired promotion episodes, 32 per task; retain an untouched final bank.
4. Add a separate 64-case composition/perturbation diagnostic suite as generation
   support becomes available. It is not the official hidden suite.
5. Log synchronized observations, goals, state, commands and outcomes in Rerun.

Measure completion, score, precision, finishing steps, complete request time,
latency tails, clamps, held steps, startup and memory. Hand the first material
failure and case evidence to data and learning.

Compare candidates on identical cases. Keep the champion until a challenger
improves outcomes without material difficult-case/deployment regressions. The paired-results CLI below aggregates public practice reports.
Scheduling and Rerun logging remain separate workstream tasks.

## Compare two saved runs

From the repository root, run

```sh
python3 -m evaluation.compare --bank quick .local/runs/champion .local/runs/challenger > paired.json
```

Choose `quick`, `promotion`, or `final_untouched` from
[`configs/evaluation.json`](../configs/evaluation.json). Each directory must contain
one complete report covering exactly the selected public task × seed bank.
Use the final bank only at candidate selection. Exit 0 writes JSON to stdout.
Exit 2 describes the rejected input on stderr. A rejected input produces no comparison.

The output lists both raw rows for every pair, effective points, the change in
official public total, per-task mean differences, completion gains/losses and
policy failure counts. Episode quality, timing of delivered calls, held steps,
clamps and safety peaks stay attached to each seed. The runner charges failed
calls against the clock too, so a row's delivered-call total can understate
charged time. Keep stderr and journals for resource and failure review. Peak
memory is a launcher log measurement when available.

## Runtime handoff

The runtime owner saves two files per run.

1. **report.json** contains the raw stdout JSON from `python -m practice run`
   (official image) or `python -m rc_runner.practice` (native).
   Capture the origin CLI's JSON separately from wrapper command echoes and logs.
2. **context.json** records the effective launch settings and pins omitted by the
   report. Capture these alongside the run. Bind the sidecar to the exact saved
   report bytes using SHA256. The CLI checks those bytes and the pinned pack and
   release against this checkout. The operator supplies hardware, native
   environment and engine identity.

Example sidecar structure (replace bracketed values with measured identities)

```json
{
  "bank": "quick",
  "execution_mode": "official-image",
  "report_sha256": "<64 hex from report.json>",
  "release_sha256": "<64 hex from runtime/release.json>",
  "pack_revision": "<40 hex from PUBLISHED_FROM>",
  "engine_revision": "<40 hex from the actual engine source>",
  "git_sha": "<40 hex from the executed policy checkout>",
  "platform": "linux/arm64",
  "hardware": "<host CPU and allocated accelerator model/count, or CPU-only>",
  "weights_manifest_sha256": "sha256:<64 hex from the mounted local weights>",
  "settings": {
    "judged": true,
    "scenario_seconds": 60,
    "max_steps": null,
    "camera_configuration": "three_view",
    "room": null,
    "act_timeout": 10,
    "warmup_acts": 3,
    "safety_stop": "measure"
  }
}
```

- Use `shasum -a 256` for file checksums. For local snapshots, including
  `--model` combined with `--weights-dir`, record
  `rc_checks.snapshot_manifest(weights_path)["manifest_sha256"]` from the pack.
  Use a materialized snapshot with regular files. For image runs downloaded
  directly by HF revision, the raw report's HF repo and immutable SHA identify
  the weights. The comparison checks image digests against the platform entry
  in the pinned release and retains the executed submission tree hash.
- Native context uses `execution_mode: "native"`, a local weights digest and
  `runtime_revision` set to `sha256:<64 hex>` of the executed native environment
  inventory (interpreter, installed packages and platform). Capture the policy
  Git SHA from the clean source used to start it. Both sides must use the same
  execution mode, runtime, platform, hardware, engine revision and settings.
  Include additional settings that differ from the launcher defaults, e.g. memory
  limits, renderer or engine options. The entire settings object is compared.
- The pack writes `act_budget_s: 90` for its published budget on every report.
  The effective budget comes from `--judged --scenario-seconds` and must match the
  team's 60-second gate. A matched step cap, fixed native room, or enforced
  protective stops are labelled modified public scenarios.
- The practice report encodes ordinary engine termination with a null
  `end_reason` and a boolean `success`. Step limits, budget exhaustion and
  protective stops retain their engine scores. A policy failure retains any
  engine score and contributes zero if its score is null. Infra failures,
  missing scores without attribution, repeated or missing cases, and
  inconsistent totals reject the comparison. Rerun an invalid bank and retain
  the original as debugging evidence.

## Verify the report schema

The portable tests include the two actual seed-0 rows from the participant
pack's native starter smoke (16 steps, zero successes). Additional cases in the
tests exercise accounting. They are synthetic. Run the pack integration test
to exercise its installed scorer and report writers, with no episodes launched.

```sh
pack="$HOME/Downloads/reality-check-practice"
PYTHONPATH="$pack:$pack/runner:$pack/checks/rc_checks" RC_TEST_OFFICIAL_WRITER=1 \
  "$pack/runner/.venv/bin/python" -m unittest discover -s tests -p test_evaluation.py -v
```

When a candidate and synchronized rollout evidence are ready for review, use
Encord's Mervin CLI to inspect the first material divergence from its paired
baseline. Retain the task, seed, journal step and candidate revision with the finding.
