# DEX-12 corrective approach handoff

Keep the geometric champion. The corrected ACT finished one of eight fresh primary trials. The geometric expert finished five. The corrected model completed the leaning-bolt trial that all three comparison arms missed.

| Primary panel | Both pads contact | Bilateral lift ≥55 mm | Completed | Protective stops | Mean score |
|---|---:|---:|---:|---:|---:|
| Corrective ACT | 2/8 | 1/8 | 1/8 | 2/8 | 10.40 |
| Original ACT | 1/8 | 0/8 | 0/8 | 4/8 | 0.00 |
| Original-only continuation | 0/8 | 0/8 | 0/8 | 8/8 | 0.00 |
| Geometric expert | 8/8 | 8/8 | 5/8 | 0/8 | 63.47 |

The two separate engineering controls yielded zero completions for all ACT arms and one for the expert. All 40 trials had matched reset state and all six reset JPEG digests across arms. Rows were checked against the compressed per-step traces. The eight-case panel supports a reproducible example of improved pickup. Its size limits confidence about the frequency of that improvement on new resets.

## Physical recovery and replication

The pilot used frozen training parent 23681000. After six rows the applied shoulder-pan target was 0.060 rad from the planned target and the measured joint state was 0.0652 rad from the applied target. After the command reconciliation the expert made bilateral contact at step 72 and reached a 57.37 mm bilateral lift at 94. Ten complete post-handoff eight-row windows qualified. The source and reproduced reset physics hashes were identical.

On fresh primary seed 98171006 the corrected ACT gripped the leaning bolt with both pads at step 133. It lifted the bolt 56.49 mm at step 523, switched to transport at 536, rested the released bolt in the tray at 661 and completed the success hold at 678. Independent command replay matched the exact terminal physics hash and score of 83.23677. The geometric expert lifted the same bolt but missed the placement. Both comparison ACT arms stopped without a qualifying lift. [Three camera views from replay](evidence/r01/98171006.png)

## Fit, runtime and ownership

The learning lane owns this core experiment under training/act_corrective_approach. Input integration revision f9b931e, preregistration 590ed33, CPU collection 0d46638, paired fits dc18cc2. Code is on learning/act-corrective-approach. The 300-parent dataset stayed frozen. Every branch used one of the existing 101 training layouts. The collection admitted 963 windows from 79 parents, excluded six branches on the recovery gate and excluded 16 on cross-platform reset-pose discrepancies. Nine admitted Linux resets matched the original physics hash exactly. The other 70 matched original task, seed, room, fixture translation and all registered part pose entries to absolute tolerance 1e-6. The Mac pilot is recorded separately.

Both fixed-step fits started from original ACT digest 520a842a and used 500 AdamW updates. The corrected arm sampled 16 original and eight corrective windows per update. The matched continuation sampled 24 original windows. Across the same four development parents, normalized action error was 0.18365 for corrected, 0.19096 for original, and 0.21194 for the matched continuation. Checkpoint selection was fixed before physical evaluation.

Corrected model SHA-256 `caf019007f8e262ca1d5657b97c9474ea5c11c3758605abc2134153d437c110f`. Private Modal volume `reality-check-flux3-pilot`. The tar contains the verified weights, normalization, geometry calibration and both self-test logs. [Content-addressed checkpoint](evidence/r01/weights.json) · [Model manifest](evidence/r01/models/corrected/identity.json)

GPU runtime used the pinned organiser image 35798e9e and RTX PRO 6000 Blackwell. The ordinary and e2fa168-guarded official self-tests each reported 10 passes and zero skips for both fitted models. Physical evaluation used the Mac practice engine, MuJoCo 4.0.1, frozen 7dc723c geometry, participant JPEGs and enforced safety. On the corrected primary runs the maximum cumulative local policy time was 27.69 s and the maximum startup was 13.99 s. These times include a local inference subprocess. Peak inference memory was not instrumented. The physical evidence covers the stock simulator. The remaining 40 even seeds in the reserved range are unused confirmation cases.

Modal reported 286.00 GPU-seconds, 1,529.47 CPU-core-seconds and 4,327.29 GiB-seconds of memory across the twelve CPU and two GPU leases. Estimated sandbox compute was $0.330 at the returned rates. The corrected GPU lease queued for 272.6 s. Both apps retired after completion. [Metered usage](evidence/r01/usage.json)

## Verification

The scaffold passed 283 tests with 16 environment-dependent skips. Full acceptance used the two actual snapshot checks, all 40 closed-loop traces, and the successful case's exact terminal replay. Production dependencies and submissions were untouched.

[Preregistered protocol](PROTOCOL.md) · [Reproduction commands](REPRODUCE.md) · [Paired case results](evidence/r01/paired.json) · [Content-addressed traces](evidence/r01/traces.json)
