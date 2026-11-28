# Standalone native qualification panel

**V1 did not qualify.** Its trained policy completed 0/8 public and 0/16 mixed repetitions. All 24 episodes ended when the native 150 N TCP-force limit was exceeded. No administrator, official platform, competition hidden task or real arm participated in these tests.

The later scratch actor gained six settled placements on identical starts. See [the actor comparison](ACTOR_V1.md).

## Frozen panel

Task EVAL-WASHER-PANEL, integration owner Vikkash, input commit `584f39fa0507e0676a8cf2ee47b66126cbf7304d`. The case list, language source, part/seat relations, room, pose variation, repetition length and force enforcement were fixed on 28 Nov at 23:17:22 UTC, before local V1 scoring began at 23:19:04 UTC. The private suite stays in the ignored workspace at `.local/washer-iteration/panel/suite.json`. Set `RC_PANEL_SUITE` to the team-owned copy on another machine.

- Suite SHA-256 `2d60788f63582d63eeb9604e3d7c3fa94b3057c6dc56d5ea527387519ed2684e`. Native practice pack `b19c5a62c68c830ffa174b880e1d592a42abd9bc`, macOS CPU, public renderer, 1,200-step limit. The first eight cases are the exact public task, room and seed selections from the team's frozen 24-case scorecard. These are locally reproducible public starts.
- Four mixed families run each of four rooms with new seeds. The washer-to-tray family adds a bolt and nut to protect. The other families use three previously authored task definitions with fresh seeds. Their task compositions are therefore familiar to the evaluation team. This panel does not establish disjoint training composition or replace an independent promotion bank.
- Entry point receives the ordinary schema-v3 observation. Scores, part contact, displacement, seat predicates, contact geometries and native safety are evaluator-only. All policy-emitted and actual applied joint rows are archived alongside per-step object positions and contact. Replays show the three current views above the three goal views.

## V1 control

The entry point was `pure_policy:PurePolicy`. Tensor SHA-256 `1519d5a92b101a725117af68a741c61136ba52d6fbba5e2a56cf70740f204afb`. The fit receipt reports random initialization, 300 original + 18 additional parent demonstrations and 45,340 supervised rows. The control policy generated every motion command using its own learned weights.

| Family | Settled | Requested part touched | Requested part touched and lifted ≥20 mm | Worst force |
|---|---:|---:|---:|---:|
| Public tray | 0/4 | 0/4 | 0/4 | 175.56 N |
| Public fixture | 0/4 | 0/4 | 0/4 | 161.83 N |
| Washer to tray with nut and bolt | 0/4 | 3/4 | 0/4 | 177.50 N |
| Nut before bolt | 0/4 | 0/4 | 0/4 | 162.21 N |
| Washer over standing bolt | 0/4 | 0/4 | 0/4 | 171.44 N |
| Washer before bolt | 0/4 | 0/4 | 0/4 | 159.02 N |

Weighted local score **0.0**. The test uses official family weights of 1 for each public and 1.5 for each mixed family, divided by 8. The only substantial displacement was a 15.75 mm washer lift in mixed-1-3. There were zero decoy seating violations; the standing bolt, a support object in that family, was touched on two starts. The runner's generic `wrong_contacts` field names all non-requested objects touched and includes this support contact. The trace provides object identity and time.

Peaks across all trials were 177.50 N force, 2.89 kg·m/s momentum and 14.36 W power. Gripper/table contacts were present on the final step in 22/24 episodes; co-occurrence cannot attribute the entire force to one contact geometry. The model reported its stage as `learned`. No joint, gripper or speed clamp/scale triggered, and zero valid zero-delta steps were emitted. Per-repetition direct policy time was 0.164–0.899 s. Native timing excludes HTTP and GPU cold startup; the separate 60 s cumulative transport-inclusive deployment ceiling remains a release check. [Per-family measurements and hashes for 24 summaries, journals and GIFs](pure-v1-result.json)

## Reproduction and matched acceptance

The general SDK runner accepts a source directory, immutable weights directory, Python `module:Class` implementing `act(obs)` and optional `load()`, an unused label, and worker count. Run from the repository root. Do not point the runner at a candidate still being trained or edited. For a deliberate repeat of the V1 control, use a new output label.

```sh
bash evaluation/evidence/washer-iteration/panel/run.sh \
  --source "$PWD/.local/release-2310/pure-source" \
  --weights "$PWD/.local/release-2310/pure-v1" \
  --entry pure_policy:PurePolicy --label pure-v1-repetition --workers 4

python3 evaluation/evidence/washer-iteration/panel/summarize.py \
  .local/washer-iteration/panel/pure-v1-repetition \
  --control .local/washer-iteration/panel/pure-v1
```

The second command verifies matching physics, instruction, full initial wire and all six image hashes per case. Every family needs four returned repetitions for a weighted result. A meaningful comparison includes correct settled placements and force stops. Use `--cases public-01 mixed-1-1` for an explicit shard. The runner saves candidate and suite digests before returning any score. All raw files live under `.local/washer-iteration/panel/<label>/<case>/`: `summary.json`, `trace.jsonl.gz` and `six-views.gif`. See mixed-1-3 for the largest lift and public-02 for a washer force stop without contact.

All 24 control episodes saved before the first aggregation attempt failed on an incorrect dictionary key. A repaired standalone summarizer validated all receipts, traces and replays and produced the result above. The original runner is archived with the V1 pin under `.local/washer-iteration/panel/pure-v1/runner-at-freeze.py`. An AST comparison verified that every function performing simulation, observation, scoring and per-episode capture was identical after the aggregation correction. No physical rerun was needed.
