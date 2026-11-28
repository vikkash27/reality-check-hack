# Compare planners on a Mac

Run from the repository root with Python 3. The benchmark uses the standard library and works offline.

```sh
python3 -m evaluation.planner_bench export .local/planners/inputs.json
python3 -m evaluation.planner_bench compare --output .local/planners/reference.json
```

Give each planner the same `inputs.json` in a fresh session with repository access disabled. This file contains the instructions, optional scene descriptions, allowed skills and response format. Keep the case manifest and previous results out of the planner session. Published instructions may already be familiar to a model. This separation prevents the exporter from disclosing the answer key and cannot establish training-data independence.

Save each model's actual JSON response, record the exact available model or deployment revision, and compare them together. If the provider did not expose a version, identify the deployment and run date and mark the version unknown. Preserve the original response if adding provider-supplied provenance.

```sh
python3 -m evaluation.planner_bench compare \
  .local/planners/neon.json .local/planners/astra.json \
  --output .local/planners/comparison.json
```

The CLI creates new output files. Pick a new path for each run. The report contains paired cases, predictions, accepted answers, correctness, timing coverage, suite and submission hashes. The local keyword planner always runs as a reference. It reads only the instruction and uses noun matching. A planner can return an empty skills list to abstain. Each imported file must cover every case exactly once. Keep unknown timings absent. Batch wall time cannot establish per-case latency.

## What the cases measure

| Cases | Scoring |
|---|---|
| 8 published bolt-to-tray and 8 washer-to-tray phrasings | Identify the correct part and tray skill. |
| 9 published fixture phrasings | Include both the smaller bolt's matching hole and the nut's hex pocket. The four phrasings with an explicit “then” require the stated order for instruction adherence. The other five accept either order. The organiser’s simulator separately accepts either placement order for this public task. |
| 2 team-authored scene descriptions | Resolve the same instruction against opposite left/right layouts. Observations are hand-written text. |
| 4 team-authored abstentions | Recognise ambiguity or a requested placement outside the four-skill vocabulary. |

The file format check rejects unexpected fields, unknown skills, duplicates, mixed packet hashes and omitted cases. A well-formed plan can still select the wrong skill. Inspect per-case correctness and group totals to understand failures. In the report, `answered` counts nonempty plans, `correct` includes justified abstentions and `latency_samples` counts only measured cases. The p50 uses the median and the p95 uses the nearest rank. The report contains no simulator completions, image-perception metrics or measured competition points. See the [published wording and scoring rules](../docs/competition/contestants/RULES.md#public-instruction-pools).

The public “bolt nearer the tray” variant describes the smaller bolt in the sampled scene. The benchmark checks the chosen canonical skill. Identifying that bolt from pixels would require a separate grounding test.

## Current frozen comparison

The browser includes Codex GPT-6.2 Astra, Antigravity Gemini 4 Neon, local Qwen3.5-0.8B, and a keyword reference. The local testers share the same camera-guided motion controller for replay. Qwen's calls were timed individually and its raw responses are saved alongside the formatting normalization. Astra and Neon returned batches with no per-case latency. Different prompt packaging and runtime make the speed and accuracy comparison specific to these tested configurations. [Qwen details](evidence/qwen/README.md) · [Astra and Neon](evidence/planners/README.md) · [Matched action outcomes](challengers/hybrid/README.md)
