# ML-03 Xiaomi fallback handoff

The 23:10 London review has a concrete negative native-runtime result. Vikkash sponsors this CORE preflight. Input code is `f9b931eecc4407231d894b8780c8025e2bca1522`, branch is `learning/xiaomi-vla-preflight`, and ownership is restricted to `training/xiaomi_vla_preflight/`.

## Verified outcome

The native model, config and processor modules import successfully in exact rc-policy-v13 with Torch 2.14.1 and Transformers 5.22.2. The self-contained processor loads and its actual affine decoder passes zero-to-mean and one-to-mean-plus-standard-deviation checks. Its native chunk is [1,10,60] with channels 0..6 active. These checks use the released statistics and custom processor.

One actual RTX PRO 6000 job ran offline with no dependency override. App `ap-iXO90tufeKfB9g4woNPBNc`, sandbox `sb-zsjnOsrEJU6NvsBsomJHA5`, run `xiaomi-native-91b33e8e7545`. It loaded the processor in 0.80 s, then failed before model weights loaded with `KeyError('default')`. The checkpoint's rotary embedding code expects the old default entry in `ROPE_INIT_FUNCTIONS`. That entry is absent from the judging image's Transformers version. This worker produced no model action prediction. Create-to-exit wall time was 291.1 s, dominated by scheduling. Billed GPU duration, model peak memory and inference latency are unmeasured.

A CPU-only compatibility port restored the analytic standard RoPE initializer and translated the legacy tied-weight declaration using the installed native Qwen implementation. It constructed a 5,053,149,696-parameter model on meta. All 1,120 stored checkpoint tensors matched names and shapes, with zero extra or wrong shapes. The only omitted state-dict key, `vlm.lm_head.weight`, was verified as the same shared parameter as `vlm.model.language_model.embed_tokens.weight` after tying. CPU schema is therefore fully accounted for. This proof is preserved at app `ap-qdn2MkCZkUHMM84vyzNsWo`.

The CPU audit also confirmed that the installed `DynamicCache` is not subscriptable. Xiaomi's DiT indexes that cache in its native forward path. Further forward API porting remains before another inference attempt can be justified. The lead stopped further Xiaomi GPU allocation for this decision window and prioritised the reviewed-data experiment.

## Native action and input boundary

The official source uses VLABench end-effector state, with model position equal to world position minus [0,-0.4,0.78], followed by Euler angles and gripper, padded to sixty channels. Its controller accumulates decoded Cartesian position increments and Euler increments into the current world tool pose, wraps angles to ±pi, and opens both benchmark fingers to 0.04 when channel six is at least 0.2, otherwise closing them. This interface needs explicit tool, coordinate/reference and gripper validation before any UR12e controller conversion.

The diagnostic worker used an explicitly synthetic VLABench state [0.45,0,0.30,0,0,0,0.04] with padding. Only RGB and instruction came from successful training parent 7791100. It did not map UR12e joint proprioception into Cartesian channels. No decoded output was fed to a robot or simulator controller. No safety, pickup or placement outcome exists for Xiaomi.

## Pins, artifacts and recommendation

Model `XiaomiRobotics/Xiaomi-Robotics-1-VLABench@f4986843002d86502e2e53079ca06d00a33abffc` is public, ungated and declares Apache-2.0. The three safetensors shards total 10,106,433,336 bytes. All published LFS SHA256 values matched staged bytes. The custom model/processor files retain Apache-2.0 and Qwen/Hugging Face notices. Companion source `0dd7aef8dc87296246aae812a1f59ccb708e5546` is Apache-2.0. The base `Xiaomi-Robotics-1-5B` checkpoint was investigated through supplied metadata, while this run staged the self-contained VLABench checkpoint.

The model and full hash inventory live on private volume `reality-check-flux3-pilot` at `/experiments/xiaomi-vla-preflight/f4986843002d86502e2e53079ca06d00a33abffc/`. CPU staging app was `ap-YvWx25HMCP0XjZPk4e4rBl`. The native GPU error report lives on `reality-check-xiaomi-vla-evidence` under `xiaomi-native-91b33e8e7545/`. Local artifacts are under this managed worktree's ignored `.local/xiaomi-vla/`. Compact hashes, launches, CPU proof and the native traceback are committed under `evidence/`.

Ruff, source compilation and Git whitespace checks pass. The project-required `make check` reported organiser `ALL PASS` and 283 tests with nine skips using the current participant engine. The scaffold holds a deliberate contract fixture. These tests do not measure a Xiaomi action policy.

Keep this candidate in technical research. Its public self-contained licence and processor are viable staging foundations, while native exact-runtime forward compatibility and a validated UR12e embodiment adapter remain open. The current decision has zero Xiaomi inference calls, zero learned updates, zero motor trials and zero public model uploads or submissions.

[Checkpoint](https://huggingface.co/XiaomiRobotics/Xiaomi-Robotics-1-VLABench/tree/f4986843002d86502e2e53079ca06d00a33abffc) · [Pinned source](https://github.com/XiaomiRobotics/Xiaomi-Robotics-1/tree/0dd7aef8dc87296246aae812a1f59ccb708e5546) · [Native GPU attempt](https://modal.com/apps/vikkash27/main/ap-iXO90tufeKfB9g4woNPBNc)
