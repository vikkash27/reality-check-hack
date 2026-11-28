# Task handoff

Copy this into the task result or pull-request description. Keep it short and include exact evidence.

```text
Task ID:
Human owner:
Agent / provider:
Lane: CORE | LIGHTWEIGHT_QA
Status: DONE | VERIFY | BLOCKED

Input code revision:
Owned paths:
Output commit / patch:
Artifacts:

What changed and why:

Verification command(s):
Observed result(s):
Not tested / remaining limitation:

For experiments:
  Hypothesis:
  Dataset revision and parent split:
  Model/export revision:
  Runtime digest and hardware:
  Case/seed manifest:
  Completion, score and relevant failure counts:
  Full /act time, startup and memory:
  Elapsed compute and cost estimate:
  Compare with:
  Continue / stop / promote recommendation:

Dependencies changed:
Exact blocker, if any:
Next ready task:
```

Use immutable artifact references. A training loss reduction alone does not establish a control improvement. A passing CPU scaffold check does not establish a real FLUX load, GPU latency or task completion.

For a Devin QA task, use the short finding format in [QA_PLAYBOOK.md](QA_PLAYBOOK.md): severity, affected files, reproduction command, observed/expected output and owner. Return reports; core owners implement and merge fixes.
