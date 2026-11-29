# Matched local benchmark for `840d303`

**The build passed 6/8 public seeds with zero protective stops and completed 0/20 held-out cases.** The submission gate requires at least one held-out success.

The candidate used main-seg epoch 11 and pose-v1 epoch 36. The baseline rerun used code `7536371` and HF weights `3aa6a60`. Each of the 20 team-authored held-out cases had the same seed, starting state and six initial camera images for both builds. All 20 baseline episodes issued zero nonzero joint commands and reached the 1,200-step limit.

| Held-out metric | Candidate | Baseline |
|---|---:|---:|
| Successes | 0/20 | 0/20 |
| Mean cumulative `/act` per episode | 6.961 s | 0.114 s |
| 90-second timeouts | 0 | 0 |
| Simulator step limits | 0 | 20 |
| Policy error exits | 19 | 0 |
| Protective stops | 1 | 0 |
| Peak TCP force | 171.83 N | 0.00 N |

## Failure phase for each held-out case

Fifteen episodes lost visual feedback during final placement alignment. The controller attempted recovery and exited while carrying the part. In four more episodes, the controller exited because it could not verify a reachable target. Two of those had begun approach, and two had only attempted localization. The remaining episode triggered a force stop during descent at step 137.

| Case | Failure phase | Step at termination |
|---|---|---:|
| `ours_b16_n24_any_b` | Final alignment | 300 |
| `ours_b16_n24_ord_b` | Final alignment | 300 |
| `ours_b16_n24_ord_n` | Approach | 26 |
| `ours_b24_n24_any_b` | Final alignment | 297 |
| `ours_b24_n24_ord_b` | Final alignment | 297 |
| `ours_b24_n24_ord_n` | Final alignment | 302 |
| `ours_b24_n36_any_b` | Final alignment | 297 |
| `ours_b24_n36_ord_b` | Final alignment | 297 |
| `ours_b24_n36_ord_n` | Final alignment | 251 |
| `ours_b30_n24_any_b` | Final alignment | 275 |
| `ours_b30_n24_ord_b` | Final alignment | 275 |
| `ours_b30_n24_ord_n` | Approach | 21 |
| `ours_b30_n36_ord_b` | Final alignment | 275 |
| `ours_b30_n36_ord_n` | Final alignment | 241 |
| `ours_n24_n30` | Final alignment | 241 |
| `ours_n24_n36` | Final alignment | 241 |
| `ours_pocket_n24` | Final alignment | 241 |
| `ours_stand_b16` | Localization | 6 |
| `ours_tray_n36_hole_b24` | Descent | 137 |
| `ours_washer_on_b24` | Localization | 6 |

## Public seeds

The controller succeeded on seeds 900000, 900001 and 900002 for both public tasks. On seed 900003, bolt-to-tray reached the step limit and bolt-and-nut-to-fixture exited when the controller could not verify a reachable target. Public peak TCP force was 87.83 N.

The [case records](heldout-cases.csv) include per-case timings, engine scores and raw record hashes for both builds. The [run summary](run-summary.json) includes the exact revisions, ONNX hashes and eight public results.

## Paired 84-case score

Across three seeds per case, `840d303` scored **18.80** against **17.62** for `7536371`, a gain of 1.18 local points. It completed 20/24 public attempts and 0/60 team-authored held-out attempts. Held-out episodes ended with 58 policy errors and two protective stops. The two force stops reached 171.83 N on the tray-and-hole task and 163.72 N on the standing-bolt task. The local score includes partial credit from the last applied simulator state on failed attempts.

See the [84 paired case records](paired84-cases.csv) and [weighted score calculation](paired84-summary.json).
