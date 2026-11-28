# Blind planner comparison

Two independent development-agent sessions received the same frozen packet on 28 November 2026. Antigravity routed one to Gemini 4 Neon, and Codex routed the other to GPT-6.2 Astra. Each was instructed to consult only the packet. The routing labels and date identify the deployment; the providers did not expose an immutable model snapshot. Each produced the raw JSON saved here. No per-case latency was collected because the requests were batched.

| Candidate | Correct plans | Correct abstentions | Cases with scene text requiring left/right selection |
|---|---:|---:|---:|
| Local noun-matching reference | 29/31 | 4/4 | 0/2 |
| Gemini 4 Neon | 30/31 | 4/4 | 2/2 |
| GPT-6.2 Astra | 30/31 | 4/4 | 2/2 |

Both model sessions abstained on “the bolt nearer the tray.” The organiser samples that wording when the smaller bolt is nearest. The text-only packet omits the camera observations needed to check that relation independently. The two models emitted identical skill sequences across this small suite. Selecting between them for deployment on these results alone would be unjustified. [Full results](../../bench_site/data/planner-comparison.json) · [Frozen stimuli](../../bench_site/data/planner-packet.json) · [Scoring protocol](../../PLANNER_BENCH.md)

Both models also identified the smaller bolt on two blind, uncropped simulator camera frames. The correct relative side changed between the two frames. This small, deliberately clear exercise leaves occlusion, contact and accurate control untested. [Images and segmentation-derived labels](grounding/) · [Per-model predictions](grounding/results.json)

## From plan to manipulation

Use the instruction and current/goal images to identify objects and destinations. Cache the plan for an episode, run a short feedback-controlled skill, and re-observe after grasp, transfer and release. On missing evidence, retry within the time budget or abstain. Public signals include RGB and proprioception. Object positions read from the engine belong exclusively to demonstration generation and evaluation. The benchmark currently supplies textual scene descriptions on three cases. Image-grounded object selection and fixture execution are the next tests.

The judged container has no external connectivity. Development models can propose plans, label examples and critique saved journals. For a live judged planner, package an offline model or distil the selected behaviour into a local controller. Time it alongside the same perception and motion executor, including HTTP overhead and the full episode budget. These design choices draw on prior work that grounds language plans in available robot skills and checks the outcomes of those skills. [Participant rules](../../../docs/competition/contestants/RULES.md) · [SayCan](https://research.google/blog/towards-helpful-robots-grounding-language-in-robotic-affordances/) · [Inner Monologue](https://proceedings.mlr.press/v205/huang23c.html)
