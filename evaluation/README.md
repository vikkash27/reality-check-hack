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
scaffold provides practice plumbing; scheduling, aggregation and Rerun logging
remain implementation tasks.
