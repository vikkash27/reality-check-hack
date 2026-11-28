# Paired FLUX public practice

On 28 November 2026, Kazy's scripted controller remained the comparison candidate. The initial FLUX UR12e head and the fitted projection both scored 0 on a full 1,200-step public bolt-to-tray episode, seed 0. Every initial RGB/goal view, joint state and instruction matched across the two resets.

| Candidate | Success | Score | Steps | Inference calls | Total inference time | Largest observed palm displacement |
|---|---|---:|---:|---:|---:|---:|
| Fresh seeded UR12e head | No | 0.00 | 1,200 | 75 | 11.43 s | 0.868 m |
| Fitted UR12e projection | No | 0.00 | 1,200 | 75 | 10.83 s | 0.648 m |

The supplied public engine reported zero task progress at every chunk boundary. Each variant produced 75 out-of-range gripper values that the team action wrapper clipped. The simulator reported zero joint-increment clamps and zero TCP or elbow speed scalings. Motion and end states differed between the two trials.

Each inference consumed the three current RGB cameras, measured joints and gripper, and instruction. The fit's own preprocessing and loader returned 16 denormalized commanded increments with absolute gripper targets per call. The worker used the team action wrapper and sent each chunk to the local official engine. Prediction time includes preprocessing, inference, transfer of the output and wrapper validation. Simulator processing and HTTP-policy transport are outside this native timing. Goal views were present in the wire observations but this fitted recipe consumes only current views. This is one directly loaded public case with a native inference caller.

[Launch and source pins](launch.json) · [Scored outcomes, hashes and latency](result.json) · [Sandbox usage](usage.json)

The private Modal volume recorded both 75-chunk action journals at the directory in the result. The local copies under `.local/playground/flux-eval-v1/` match their SHA-256 values. Across the two journals, all 2,400 applied physics steps have an engine state hash. Warmup and load times reflect a shared sandbox and compilation cache.

To reproduce after the fit exists on the private volume, run from the team checkout with the configured Modal Python client and a fresh output directory. The participant bundle and pinned upstream checkout must match the launch record.

```sh
python -m infra.modal.fit_rollout \
  --fit-run playground-20261128T134511Z-3485b12f \
  --fit-source /path/to/fit-source \
  --upstream /path/to/flux-action \
  --seed 0 --steps 1200 --output .local/playground/flux-eval-repeat
```
