# dexterous-act-submission

Reality Check policy (team Dexterous): LeRobot 0.7.0 ACT (ResNet-18, 100-step network chunk, first 16 rows returned) trained on 300 stock demonstrations,
with a command-path soft-barrier safety wrapper (default variant soft_f; optional contact guard RC_ACT_CG=1).

- Entry point: `policy.entrypoint:ACTPolicy` (`manifest.json`)
- Weights: Hugging Face `Kazybek/dexterous-act-v2c-sub` (public), mounted at `/weights`
- Code is Python source only; `rc_sdk/` is the starter copy (judging uses the image's own)
- Self-test: `python3 scripts/selftest.py --weights <downloaded snapshot>`

## Provenance
- Policy: team Dexterous ACT, from-scratch run v2c (chunk 100, colour jitter + random affine), step 12,000.
- Wrapper variant `soft_f` (default); contact guard via `RC_ACT_CG=1`; older variants `base` / `te_tight` via `RC_ACT_VARIANT`.
- Standard-suite results (12 seeds/public task, local evaluator): total 3.03, 0 protective stops, 11/40 reps with a 150 N+ contact.
