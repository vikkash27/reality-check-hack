# DEX-16 promotion evidence audit

QA lane, Claude Opus 5.5 via Devin, for Vikkash. Scope is `evaluation/promotion_audit/` only. The audit used CPU only and read evidence committed in Git. It ran no physics, no Modal jobs and no uploads, and it read no sealed outcomes. Refs and SHAs are in [scorecard.json](scorecard.json). Run 88 refers to the handoff on `origin/main` 64daee4. The other inputs are grey-kit 3e8f147, nut 17e77e6, washer 1090660 and curriculum 0cd2e6b.

```sh
python3 -m evaluation.promotion_audit.audit --out evaluation/promotion_audit/scorecard.json
python3 -m unittest evaluation.promotion_audit.test_gate -v
```

## Proven from committed evidence

- **Run 88.** The weighted total (public + 1.5 × hidden) / 8 is 14.523, against the recorded 14.52. The tray task completed 3/4 and the fixture task 2/4. Both means match.
- **Kit native panel.** On 64 pairs, the kit placed 11 cases that Run 88 missed and lost none (exact McNemar p = 0.00098). Every pair marked `same_actions` had an identical outcome.
- **AMD64 HTTP panel.** In all 8 journals, the physics hash and all six camera hashes were identical across baseline, handoff and kit.
- **Sealed kit.** The denominators are 13 cases over 11 parents. The two sibling parents (03 and 04) are scored with their parent.
- **Grey-kit adapter.** Reset and observation hashes match across arms. On the three held-out layouts, FLUX-31 placed 2/3, the same as classical, but its mean score was 0.70 lower. **The gate rejects it.**
- **Nut perception.** All 11 arms × 16 requests share reset and wire hashes. The zero-feature and RGB arms produced byte-identical response streams to FLUX. **The model has no causal effect on placements**, which the nut HANDOFF already reports.
- **Washer correction.**
  - The six seed groups do not overlap.
  - The curriculum parents come from the curriculum `train` arm.
  - `panel.py` hashes only rows that actually executed. It hashes each `env.target` delta after its step and stops at `done`.
  - All arms used the same reset and the same release JPEG.
  - Bolt and fixture action traces are byte-identical to stock.
- **Public curriculum.** The frozen sealed set is 32 seeds (7942500–7942531), separate from train and validation. `assemble.py` only accepts train and validation cases.

## Findings (none of them raises a candidate's published score)

| Sev | Finding | Files | Repro |
|---|---|---|---|
| low | The washer `zero` control feeds raw zeros into `(x-mean)/scale`. The `random` control draws one Gaussian per frame across all 1,440 channels. Neither one is the training-mean input, so a future "FLUX beats zero" result could be a strawman win. The published result is not inflated, because zero tied FLUX at 11/12. | `training/public_washer_correction/head.py` `picker` | `test_gate.WasherControlRepro` |
| low | The nut `action_sha256` hashes every full policy response, including chunk tails that never ran. Equality claims still hold. The "changed stream" counts (shipping 15, disabled 6, native_goal 15) may include differences that exist only in those tails. | `evaluation/challengers/fastener_goals/benchmark.py:52` @17e77e6 | `nut.action_hash_is_executed_rows` |
| low | None of the 64 native pairs carries a reset or camera hash in Git. The README's same-reset claim can only be checked for the 8 AMD64 journals. | `evaluation/evidence/run88-handoff/kit-native.json` | `kit_native.reset_hashes_committed` |
| low | The grey-kit zero/early-hold control ran only on the Mac CPU renderer, and none of its reset hashes match the GPU FLUX arms. FLUX against zero was therefore never paired. `engine.py` also records no action hash. | `training/grey_kit_adapter/engine.py`, `evidence/mac_cpu_controls.json` | `grey_kit.causal_control_same_reset_as_flux` |
| low | `shard-00` contains both train and validation windows. `assemble.py` keeps each row's split label, but any consumer that treats whole shards as training data leaks validation. | `data_pipeline/public_curriculum/shards.json` | `curriculum.mixed_split_shard` |
| info | On the washer panel, the `train_mean` control was added after the RGB test results were seen. Neither arm at 12/12 (RGB or train_mean) can be promoted from this panel. RGB scored 0.83 below train_mean, winning 2 cases and losing 4. | washer `HANDOFF.md` | `washer.rgb_gate_vs_fixed_offset` |

## Gate: RGB 12/12, FLUX 11/12, zero 11/12

The washer `report.py` gate requires FLUX to place more than every control. That gate rejects this case correctly. It cannot separate two arms that both reach the 12/12 ceiling, and it ignores which cases changed.

[gate.py](gate.py) compares arms in this order:
1. Fewer placements than any control means rejection.
2. More placements only counts as a win with paired evidence: McNemar or sign-flip p ≤ 0.1.
3. When placements tie, the exact paired sign-flip test on per-case scores decides.
4. A causal control with identical executed actions gives no evidence for the candidate.

On the real washer data:
- **Against RGB:** worse (11 vs 12).
- **Against zero:** unresolved. Each arm placed one case the other missed, and the sign-flip p is 0.54.
- **Against stock:** better (11 vs 8, sign-flip p = 0.0088).
- **Result:** REJECT.

A ceiling tie such as 12/12 against 12/12 is still separated by the per-case scores (unit test).
