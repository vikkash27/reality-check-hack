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
improves outcomes without material difficult-case/deployment regressions. The
bank runner captures public practice reports for the paired-results CLI.

## Run a bank

Prepare the participant pack and a dedicated public engine as described in
[local practice](../docs/PRACTICE_LOCAL.md). Use a clean committed policy
checkout and a complete, immutable local weights directory. The output path
must be new, and must be Git-ignored or outside the checkout.

For a native run with an engine built from the imported pack:

```sh
pack=.local/contestant-pack
python3 -m evaluation.run_bank --bank quick --mode native \
  --engine http://127.0.0.1:8090 --engine-revision "$(cat "$pack/PUBLISHED_FROM")" \
  --weights /absolute/path/to/export --output .local/runs/challenger-quick
```

Native mode starts and stops its own SDK policy. Use `--policy-python` to select
the Python environment that has the policy dependencies. On Linux, choose
`--mode image` to use the official policy image and pass `--gpus all` or the
allocated NVIDIA device IDs for a GPU snapshot. On macOS, choose
`--mode desktop` to run the official launcher inside the Docker Desktop VM on
CPU. Desktop mode uses the existing helper and the pack imported in this
checkout. The other modes accept `--pack /absolute/path/to/prepared-pack`.

For a local Docker engine, also pass `--engine-container rc-engine` to inspect
the running engine image and configuration. A container built with
`--build-arg RC_ENGINE_REVISION=<source SHA>` supplies the revision
automatically. Otherwise, pass the actual source SHA with `--engine-revision`.
The engine reports its renderer, JPEG configuration, safety mode and library
versions in `/readyz`. Supply the revision from the engine you launched, since
that endpoint does not identify its source commit. Use the default cell and
camera settings for standard comparisons.

- `report.json` preserves the official launcher's stdout byte for byte.
- `context.json` binds the report to the bank, Git SHA, pack, release, engine
  facts, actual policy image digests or native inventory, hardware, settings
  and the shared snapshot-manifest hash. Native runs include `runtime.json`.
- `practice.log` and `journals/` preserve the launcher's stderr and official
  episode journals. Native runs include `policy.log`.
- `run.json` records the commands, run status and any error. A failed launch
  retains its available logs, journals and stdout, including partial output.
  The runner writes `context.json` only after a successful exit and report
  validation.

Use `--max-steps` to cap episodes or `--seed-limit` to select the first N seeds
per task for diagnostics. Capped runs are labelled modified public scenarios.
Seed-limited reports fail the comparator's full-bank coverage check. Leave
both flags out for standard bank runs and reserve `final_untouched` for
candidate selection.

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

## Report interpretation

- Both sides must use the same execution mode, runtime, platform, hardware,
  engine revision and settings. Use the same bank command and launch setup
  when changing the candidate. The comparison checks the report bytes and
  resolves the policy image digest against the platform's pinned release.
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

## Review an episode in Rerun

[Rerun](https://rerun.io) is a timeline viewer for robot data. `evaluation/rerun_journal.py`
turns practice-runner journals (`--judged --journal-dir DIR`) into one `.rrd` recording with a
tab per episode. Each tab shows the three cameras and goal views, joint positions, action deltas,
gripper opening against its target, palm path, `/act` latency and chunk length, clamp, hold and
failure events, and the outcome summary. It is a development tool. The judged policy never imports it.

```sh
pip install rerun-sdk                      # viewer and SDK, development machines only
python -m evaluation.rerun_journal .local/runs/x/journals --out .local/runs/x/review.rrd
rerun .local/runs/x/review.rrd             # or pass --spawn instead of --out
```

By default, judged journals hold joint state, actions and a packed simulator snapshot for every
step, but camera images only as digests. To see frames, re-render them from the snapshots with a
local engine that serves the replay endpoint. Start the engine with `RC_ENGINE_REPLAY=1` and the
same tasks, then pass `--engine http://127.0.0.1:PORT --render-every 5`. Hidden-task journals
cannot be re-rendered locally.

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
Encord's review workspace to inspect the first material divergence from its paired
baseline. Retain the task, seed, journal step and candidate revision with the finding.
