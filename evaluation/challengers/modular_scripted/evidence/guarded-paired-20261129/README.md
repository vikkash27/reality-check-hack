# Guarded controller paired benchmark, 29 November 2026

The guarded controller scored **0.00** across 84 local simulation episodes. The saved baseline scored **17.62** on the same resets. The candidate missed the public, authored held-out and score gates. Nothing was submitted.

| Measure | Guarded controller `e7efa6c` | Saved baseline `7536371` |
| --- | ---: | ---: |
| Estimated score across 84 episodes | 0.000000 | 17.620273 |
| Original public successes | 0/8 | 6/8 |
| Original team-authored held-out successes | 0/20 | 0/20 |
| Public successes across all seeds | 0/24 | 19/24 |
| Team-authored held-out successes across all seeds | 0/60 | 0/60 |
| Protective stops | 0 | 0 |
| Peak TCP force | 0.00 N | 87.83 N |
| Episodes over 120 N | 0/84 | 0/84 |

The estimate weights the two public tasks at 25% in total and the 20 team-authored held-out tasks at 75%. Each of the original 28 cases had two additional frozen seeds. The simulator state and all six camera images matched at reset for every pair. All 84 baseline result files matched their saved hashes. Both arms finished with zero runtime errors. The estimated score difference was −17.62 points, with a paired case-bootstrap 95% interval of −20.21 to −15.61 on this panel. Flange speed was unrecorded across both arms. [Scorecard](paired-scorecard.json) · [Episode scores and failures](paired-episodes.csv)

## What ended each candidate episode

| Controller stop reason | Episodes | Last recorded controller phase |
| --- | ---: | --- |
| Episode watchdog | 78 | 46 localize, 17 approach, 11 observe, 2 detect, 2 head approach |
| Geometry disagreed with the locked target and exhausted retries | 6 | 6 observe |

The watchdog fired between steps 71 and 85 on all 24 public episodes. After the controller stopped acting, all 84 candidate episodes reached the simulator's 1,200-step limit. The traces give the phase at the stop. They do not establish that a speed cap caused it.

## Checkpoint selection and pose training

Both main-seg FP32 ONNX exports were evaluated on the same 2,520 validation images. The native `best.pt` matched epoch 11. The stripped terminal `last.pt` stored epoch −1, and each of its 561 deployable tensors matched `epoch15.pt`, which stores zero-based epoch 15 (training epoch 16).

| Mask metric | Epoch 11, selected | Re-exported epoch 16 |
| --- | ---: | ---: |
| mAP50–95 | 0.55009 | 0.54511 |
| mAP50 | 0.89727 | 0.90091 |
| M16×50 bolt AP50–95 | 0.5285 | 0.5316 |
| M30 nut AP50–95 | 0.6499 | 0.6633 |
| Fixture AP50–95 | 0.9876 | 0.9883 |

Classes below 0.50 at both epochs were M12, M16 and M24 nuts and M12, M16 and M20 washers. The M20 nut also fell below 0.50 at epoch 16. The benchmark used the higher overall mask mAP50–95 and the latest compatible 14-keypoint pose export, epoch 8. [Checkpoint hashes and selection](checkpoint-comparison.json) · [All class metrics](per-class-mask-ap.csv) · [Epoch 11 validation](epoch-11-validation.json) · [Epoch 16 validation](epoch-16-validation.json)

The separate expanded pose-v1 image included `data_pipeline` and passed a CPU training batch with six labelled images, finite gradients and an optimizer update. On one H100, epoch 1 reached 225/225 batches in 29.57 seconds including validation. Pose mAP50–95 was 0.43792 on 1,200 expanded validation images. Training finished after 42 epochs. Epoch 36 was best, ONNX export succeeded, and the container exited. This expanded model uses 18 keypoints. [CPU batch](pose-v1-cpu-batch.json) · [First epoch](pose-v1-h100-start.json) · [Training and export](pose-v1-finish.json)

## Build and verification

The candidate was `modular_scripted.generic_policy:TrainedGenericPolicy` at `e7efa6c2a00e16d425fb30e1396450e631c5c227`. Its exact capsule passed the organiser's offline ARM64 selftest, 10/10 with zero skips. The baseline used `753637115dd28c9a50d810723d1a7d83cf37e991` and weight revision `3aa6a607cc642162ffb4c6c0946070bb4abf1fed`. The obsolete epoch-2 candidate was stopped at 68/84 and contributed no rows. [Selftest and capsule hashes](arm64-selftest.json)
