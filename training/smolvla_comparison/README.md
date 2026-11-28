# DEX-12 · SmolVLA on the UR12e development benchmark

**Retain the executor.** Both fitted native models completed 0 of 4 resets, scored 0.00 and stopped on every run with 20% action authority. The executor alone completed one fixture task, averaged 22.44 and had zero stops. These results support the executor for this protocol. The broader question of which foundation model is best for UR12e remains open.

| Policy on the same four resets | Completed | Mean score | Protective stops | Worst case p95 per call | Largest cumulative act time |
|---|---:|---:|---:|---:|---:|
| Unmodified executor (shadow) | 1/4 | 22.44 | 0 | 18 ms | 1.20 s |
| Executor + fitted SmolVLA | 0/4 | 0.00 | 4 | 160 ms | 12.63 s |
| Executor + fitted native FLUX.3 Action | 0/4 | 0.00 | 4 | unavailable | 36.52 s |
| Executor + FLUX patch-embedding student | 0/4 | 0.00 | 3 | 20 ms | 0.83 s |
| Executor + RGB student | 0/4 | 0.00 | 3 | 28 ms | 0.83 s |
| Executor + state student | 0/4 | 0.00 | 1 | 20 ms | 0.61 s |
| Executor + zero increments and measured opening | 0/4 | 0.00 | 0 | 19 ms | 0.88 s |

The zero mixture attenuates executor arm motion by 20%. Its loss of the executor's fixture completion shows that changing action authority alone can break the trajectory.

| SmolVLA reset | Terminal step | Protective stop | Calls | p95 | Cumulative |
|---|---:|---|---:|---:|---:|
| Bolt, office, 25161000 | 623 | TCP force 150.3 N | 73 | 160 ms | 12.63 s |
| Washer, workshop, 25161001 | 664 | TCP force 159.8 N | 68 | 155 ms | 7.82 s |
| Fixture, industrial bay, 25161016 | 1,013 | J3 reached −160.003° | 88 | 137 ms | 9.27 s |
| Fixture, real cell, 25161017 | 430 | J3 reached −160.003° | 51 | 113 ms | 5.00 s |

These are safety-enforced public simulator episodes. The two force stops use the local opt-in threshold. The competition documents that threshold as observation-only during normal judging. All p95 values come from timing individual calls. SmolVLA inference ran on an Apple M4 Pro via MPS and local pipes. Native FLUX inference ran on a remote RTX with a private bridge, including an extra goal-intervention call at reset. The other controls ran locally. The timings include preprocessing, prediction, executor and action conversion, and exclude simulation and HTTP. A judged-runtime throughput comparison would require both hybrids running on the same GPU and transport. [Per-case outcomes and post-clamp hashes](evidence/episodes.jsonl) · [Native FLUX receipts](evidence/native-flux.jsonl) · [Originating FLUX experiment](https://github.com/vikkash27/reality-check-hack/tree/4a7faf12c622910a4347426aa3103c416a05535a/evaluation/scale_public_fit/evidence/native-100)

## What was matched

- Native FLUX and SmolVLA used the identical archive `fee7a908eafa12c39017ca2842c207e938a213e725843fc8f09b883e61fb00b0` from index `9d3e8f386e91cea2c74a1e609fb22ceac2ea7fa905789cf0a0d69f60c97d85a5`. It has one clean window per training parent, 34 bolt, 33 washer and 33 fixture. Each window contains one observation with six images and 16 applied commands. Six other parents supplied validation metrics. Four separate development seeds supplied terminal scores. The sealed panel remains available for its planned evaluation.
- Both native models used pack `60b22acaa2deda6b93b18d8af04e178f62a7c561`, executor `7dc723c6ce81fac35d72a179f6be42bc5663d0c3`, the same safety profile, reset state hashes and all six reset JPEG hashes. The measured controls reproduced every applied-action SHA-256 and score from the 100-parent release across 20 runs. Those older files recorded state hashes. The camera check uses the same four resets recorded by the 300-parent development shadow and independently cross-checks the native 100-parent FLUX receipts.
- Both deliver the first six predicted rows to the original mixer. Each executed row is 80% executor plus 20% student, repeating the sixth prediction if the executor supplies a longer chunk. The simulator integrates six increments in radians into its persistent commanded target and applies an absolute gripper opening. The per-episode SHA-256 covers little-endian float64 applied target differences and gripper after each simulator step. The executor still tracks its own proposals, a known source of divergence under this mixing rule. No evaluator state is a policy input.

## What the SmolVLA fit learned

The full 450,046,176-parameter LeRobot policy loaded strictly from the pinned Apache-2.0 checkpoint. The fit updated 78,512 parameters in its pretrained state, action-input and action-output projections. All transformer blocks ran in the forward pass. Each of three camera slots received the corresponding current frame above its goal frame, in wrist, left and right order. The policy used native image preprocessing at 128 × 128 and the pinned local tokenizer for the instruction. Its seven state channels are measured arm radians and opening. Labels are six applied target increments and absolute opening. The training parents alone determined per-channel means and standard deviations. Serving reverses the action transformation, checks finiteness, then clamps to event limits. It draws a fixed noise tensor and uses two denoising steps. The exported adapter is 314,592 bytes. [Base weights and checksums](evidence/base-source.json) · [VLM configuration and tokenizer](evidence/vlm-source.json) · [Fit and export](evidence/export.json)

On the six validation parents, mean absolute joint error fell from 0.00894 to 0.00609 rad and absolute opening error from 0.507 to 0.354 after fitting. Predicting zero increments and retaining the measured opening achieved 0.00559 rad and 0.239. Replacing all three goals with their corresponding current images changed at least one output, with a maximum change of 0.00272 rad and 0.0303 opening units. Repeat predictions were identical. These diagnostics measure sensitivity and prediction error. Closed-loop scores determine promotion. [Fixed-noise intervention](evidence/goal-probe.json)

## Limits of this comparison

Both native policies received 160 optimizer updates. SmolVLA used four windows per update, or 640 exposures. FLUX used one window per update, or 160 exposures, adapting 218,112 parameters in two late attention blocks and its action projection. Their native camera conditioning, normalization and inference recipes differ. The patch, RGB and state controls used the same 100 training parents with more windows per parent and 14 epochs. The four-case development panel was previously used for diagnosis. Architecture ranking would require a larger independent evaluation and comparable tuning budgets. Both frozen adapters fell below the submission gate.

## Runtime and handoff

Learning owner, DEX-12 CORE. Input integration commit `81ca49d9e4cb5c2bba4afc3a88d08440f28f6709`. Owned path `training/smolvla_comparison/`. Training code `423ce8f39bc236e8cbf832a1f821d2a61e24b34b`. One network-blocked RTX PRO 6000 Modal sandbox, immutable project volume `reality-check-flux3-pilot/runs/smolvla-comparison/smolvla-100-d6594865ce81/`. For an offline model mount, copy `base/`, `vlm/` and `adapted/` together. Adapter SHA-256 `a17ef6d3bd0669f35162501d679208a4e21af6696cbf5c81781b82810b77638c`. It requires the pinned base and tokenizer. Both upstream repositories declare Apache-2.0. [SmolVLA](https://huggingface.co/lerobot/smolvla_base/tree/5e8d12a6e2975b0e5e5fce7c8caf47c371d257b6) · [SmolVLM2](https://huggingface.co/HuggingFaceTB/SmolVLM2-500M-Video-Instruct/tree/4cde9d208e19519c36917aa170fffc7e381aa0ad)

The judged amd64 image supplied Python 3.12, LeRobot 0.7.0, Transformers 5.22.2, torch 2.14.1, torchvision 0.29.1, safetensors 0.8.0, num2words 0.5.14, NumPy 2.2.6 and Pillow 13.0.0. Training, validation and strict base/delta reload took 37.92 s. The separate standalone policy passed the organiser's actual-model self-test with 10 passes, including load in 5.6 s and a cold six-action response in 15.44 s. Full hybrid HTTP practice and a hardware-robot run remain untested. No leaderboard submission was made. [Exact-image self-test](evidence/gpu-selftest.txt) · [Image and allocation](evidence/launch.json)

The provider metered 104.00 GPU seconds, 208.00 CPU-core seconds and 1,664.00 GiB-seconds of RAM. Estimated sandbox compute was **$0.107**, using the published GPU rate and sandbox CPU and memory rates. The full 1,000-second allocation ceiling at maximum resources was $1.22. This corrects the preliminary estimate, which used the lower standard CPU and memory rates. The retained volume payload is under 1 GiB. [Provider meter](evidence/usage.json) · [Modal pricing](https://modal.com/pricing)

### Reproduction

From the repository root, verify the retained score table with `python3 training/smolvla_comparison/verify.py`. To reproduce training, `assets.py ASSETS` downloads and checks the two pinned source manifests. In an explicitly budgeted new run, `launch.py ASSETS SCALE_FIT_ROOT NEW_OUTPUT` uses the native panel and frozen fit record there. It requires an authenticated Modal Python environment. To inspect validation locally, run `probe.py ASSETS EXPORT_DIR NATIVE_PANEL_TAR REPORT_JSON` under the package versions above.

For physical reruns, use a checkout of `learning/scale-public-fit` at `b1ddda70a28e52d7be11c5ab58d79fd08c2fba54` for the importable evaluation code. Use the original collector env.sh and verified stock assets. Run from that checkout. The external script path below points to this lane. The original fit directory also supplies the 300-parent development shadow reset hashes.

```sh
source "$SCALE_ROOT/env.sh"
export PYTHONPATH="$PYTHONPATH:$SCALE_FIT_ROOT/src/data_pipeline"
export HF_HUB_OFFLINE=1
"$SCALE_PY" "$SMOL_LANE/physical.py" "$SCALE_FIT_ROOT" "$NEW_RESULTS" \
  --python "$SMOL_PY" --assets "$ASSETS" --export "$EXPORT_DIR" --device mps \
  --arms smolvla shadow zero state rgb flux
```
