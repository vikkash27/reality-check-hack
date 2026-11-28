# Classical controller and direct FLUX on public bolt seed 0

This is a single known development case. The classical hybrid selected the bolt-to-tray camera and IK controller through its rule planner. The two direct FLUX policies are the original seeded UR12e action head and the first fitted projection. Their live closed-loop results come from the earlier RTX PRO 6000 run. Their archived commands were also applied step by step in the same local evaluator as the classical controller.

The participant engine, `engine-v2` scorer, public profile, three 640×360 camera roles, JPEG quality 90, seed 0, and 1,200-step budget were fixed. The seeded room was selected by the engine. Each file of the local participant-engine tree listed in the original FLUX archive was compared byte-for-byte with the supplied zip. The report includes the archive SHA, renderer and physics versions, controller file hashes, model evidence hashes and the SHA of each archived command journal. No model was trained for this comparison.

## Results

| Controller and run | Completed | Score | Peak chunk-end progress | Steps | Calls |
|---|---|---:|---:|---:|---:|
| Classical closed-loop on Mac | Yes | 99.344 | 1.00 | 222 | 37 |
| Hold open on Mac | No | 0 | 0 | 1,200 | 75 |
| Initial FLUX head, live on Modal | No | 0 | 0 | 1,200 | 75 |
| Fitted v1 projection, live on Modal | No | 0 | 0 | 1,200 | 75 |
| Initial FLUX commands, replayed on Mac | No | 0 | 0 | 1,200 | 75 |
| Fitted v1 commands, replayed on Mac | No | 0 | 0 | 1,200 | 75 |

All four local resets gave the same six JPEGs, proprioception, instruction fingerprint and initial physics hash. The room was `office`, and the instruction was “Set the bolt down in the tray.” The classical controller obtained full precision after 11.1 simulated seconds. All runs had zero recorded joint increment clamps and TCP or elbow speed scalings. Each live FLUX variant clipped 75 raw gripper predictions at its separate action wrapper.

The original Linux AMD64 NVIDIA/EGL runs and the macOS ARM64/CGL evaluator use MuJoCo 4.0.1 and the same 219 verified participant-engine files. Their reset observation hashes differ, and none of the 1,200 exact float64 substep hashes matched across platforms for either replay. The recorded actions nevertheless reproduced the zero task scores and the original maximum palm displacements to the reported precision (0.868 m initial and 0.648 m fitted). New live FLUX decisions on the Mac's pixels have not been measured. The comparison supports retaining classical control on this case. Seed 0 informed classical controller development, so this result does not measure generalisation.

The 37 native classical policy calls totalled 0.072 seconds on the Mac. The 75 live FLUX predictions totalled 11.435 seconds for the initial head and 10.827 seconds for v1 on the RTX PRO 6000. These measurements exclude policy HTTP transport, use different compute and chunk sizes, and have different warmup treatment. The classical controller uses current and goal observations, while the FLUX recipe uses only current views, proprioception and text. The hybrid source matches the candidate integrated in `2395282f0e3ade163b0840498e4b888506b35d58`, with calibration `ab823f483316f619f091c7a2201249b8ef1f5127`.

## Reproduce

Use the cached Kazy release and the two FLUX journals copied from the Modal volume. The runner verifies each journal against the published rollout result. The `--archive` and `--flux-journals` flags override the local defaults. Run from the repository root and choose a new result path.

```sh
PYTHONPATH=.:rc_sdk:.local/playground/cv413 \
  "$HOME/Downloads/reality-check-practice/engine/.venv/bin/python" \
  evaluation/evidence/classical_vs_flux/run.py --out /tmp/classical-vs-flux.json
```

The fresh local trials use a private, in-process official EpisodeManager. They require no running playground services, network, GPU inference or cloud allocation. Only the public observation reaches the policy. The evaluator reads simulator state hashes and progress after each action chunk.

[Machine-readable comparison](result.json) · [Original paired GPU results](../flux_playground/result.json) · [FLUX launch and model revisions](../flux_playground/launch.json)
