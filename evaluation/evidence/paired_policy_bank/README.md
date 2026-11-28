# Fitted FLUX V1 and classical hybrid on eight public practice cases

The hybrid completed 4/8 cases and averaged 48.54 points. Fitted FLUX V1 completed 0/8 and averaged 0.00. Each number comes from the organiser's public engine in an offline sandbox. Both policies received identical starting observation and simulator-state hashes in all eight comparisons.

| Public task | Seed | FLUX score | Hybrid score | FLUX steps | Hybrid steps | FLUX act (s) | Hybrid act (s) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Bolt to tray | 0 | 0.00 | 99.34 | 1,200 | 222 | 11.698 | 0.119 |
| Washer to tray | 1 | 0.00 | 95.10 | 1,200 | 298 | 12.059 | 0.306 |
| Bolt to tray | 2 | 0.00 | 99.15 | 1,200 | 225 | 11.634 | 0.196 |
| Washer to tray | 3 | 0.00 | 94.76 | 1,200 | 305 | 11.397 | 0.299 |
| Bolt and nut to fixture | 0 | 0.00 | 0.00 | 1,200 | 1,200 | 11.580 | 0.001 |
| Bolt and nut to fixture | 1 | 0.00 | 0.00 | 1,200 | 1,200 | 11.749 | 0.002 |
| Bolt and nut to fixture | 2 | 0.00 | 0.00 | 1,200 | 1,200 | 11.836 | 0.001 |
| Bolt and nut to fixture | 3 | 0.00 | 0.00 | 1,200 | 1,200 | 11.931 | 0.001 |

The engine determines completion and quality. The hybrid selected its existing camera-based tray controller from the instruction. Its fixture executor was unavailable, so the hybrid held position on all four fixture cases. Per-episode controller diagnostics describe the controller's own final stage. For example, the engine still awarded success for washer seed 1 after the controller reported exhausting its search or retries.

## Method

One native AMD64 v13 sandbox ran the official MuJoCo engine with EGL rendering on an RTX PRO 6000. Each trial used the public profile, three cameras and a 1,200-step cap. A policy took successive action chunks until engine termination. Both policies loaded once. One separate warmup request per policy preceded scoring. Actual action time per row measures synchronous native preprocessing, inference and action assembly. The measurement excludes simulator time, policy HTTP transport and warmup. FLUX loaded in 50.027 s and its first warmup action took 18.153 s. Across all eight scored episodes, FLUX spent 93.884 s in actions and the hybrid spent 0.926 s.

The official participant pack, public simulator, software and fitted snapshot were pinned before launch. Every paired reset matched the complete simulator state and the goal, current images, instruction, proprioception, task ID and step. Each episode record contains both initial hashes, a digest of the ordered action chunks, a digest of every applied physics-step hash and the terminal engine hash. Each policy received only the public observation. FLUX V1 uses current images, instruction and proprioception. Its fitted recipe does not consume the goal images.

The single sandbox used 235.54 GPU seconds at an estimated $0.34. The estimate includes reserved CPU and memory at the recorded workspace rates. This small public practice bank measures these eight cases. It carries no official leaderboard score.

[Episode scores, timings, completion and hashes](episodes.json) · [Matched comparison](summary.json) · [Source and weight pins](launch.json) · [Runtime and warmup](environment.json) · [Resource usage](usage.json)

## Reproduction

Verify the saved evidence locally with `python3 evaluation/evidence/paired_policy_bank/verify.py`. To repeat the native bank, use a configured private Modal client, the pinned participant pack, the cached Kazy release and an upstream FLUX Action checkout at the revision used by the source exporter.

```sh
python -m infra.modal.paired_policy_bank \
  --upstream /path/to/flux-action \
  --output .local/paired-policy-bank/repeat
```
