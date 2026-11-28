# Xiaomi VLA fallback preflight

This is ML-03's bounded technical fallback for the 23:10 London review on 28 November. Vikkash sponsors the workstream. Input code is `f9b931eecc4407231d894b8780c8025e2bca1522`, owned paths are `training/xiaomi_vla_preflight/`, and branch is `learning/xiaomi-vla-preflight`.

The self-contained public checkpoint is `XiaomiRobotics/Xiaomi-Robotics-1-VLABench@f4986843002d86502e2e53079ca06d00a33abffc`. Its model card declares Apache-2.0 and the repository is ungated. All three safetensors shards, native custom model/processor/configuration, tokenizer, template and benchmark normalization statistics are staged together. Every shard's SHA256 matched the published Hugging Face LFS digest. Native model and processor files retain Apache-2.0 headers and Qwen/Hugging Face attribution. The official companion source pin is `0dd7aef8dc87296246aae812a1f59ccb708e5546` with Apache-2.0 licensing.

The initial no-GPU audit imported configuration, model and processor successfully in the exact judged v13 image with Torch 2.14.1, Transformers 5.22.2 and no FlashAttention package. The official reference uses Torch 2.8.0 and Transformers 4.57.1. A successful import is an initial compatibility check. Loading and forward execution receive their own recorded outcomes.

## Native action semantics

The native VLABench key is `vlabench_choice`. The model returns ten rows with sixty channels. The processor decodes each row with that timestep's released mean and standard deviation. The first seven channels are active for this embodiment. The official controller accumulates the first three Cartesian translation increments and next three Euler increments into the current world end-effector pose, wraps angles to ±pi, then thresholds the seventh channel at 0.2. Values at or above the threshold open both benchmark fingers to 0.04, otherwise they close. The source subtracts [0,-0.4,0.78] from world position to construct model input. Those benchmark conventions require a validated frame/tool/gripper adapter before UR12e motion.

The smoke supplies the native state schema with an explicitly synthetic seven-value example [0.45,0,0.30,0,0,0,0.04] padded to sixty channels. It consumes only RGB and the instruction from a verified training-only practice packet. It does not reinterpret measured UR12e joints as Cartesian state. The job decodes outputs for diagnostics and sends no command to a robot or simulator controller.

Three-view input uses the actual wrist, left and right photos with explicit labels. The six-view variant appends this parent's rendered goal photos, and a paired goal swap replaces those with current photos. The source exposes a generic multimodal prompt. It has no separately trained goal-image field, so numeric sensitivity and actual goal-directed competence require distinct evidence.

## Reproduction

Use the existing Modal environment and an authenticated team workspace. Provide the training-only real RGB packet under the private input paths named by the launcher. Staging uses a networked CPU worker. Import and native-schema audits use CPU. The one bounded native GPU job blocks network access, reads only from the mounted snapshot and writes under /scratch.

```sh
python -m training.xiaomi_vla_preflight.stage_modal
python -m training.xiaomi_vla_preflight.runtime_modal
python -m training.xiaomi_vla_preflight.native_schema_modal
python -m training.xiaomi_vla_preflight.smoke_modal
```

The exact pinned snapshot is in the private volume `reality-check-flux3-pilot` under `/experiments/xiaomi-vla-preflight/f4986843002d86502e2e53079ca06d00a33abffc/`. GPU reports and decoded diagnostic arrays live in the separate `reality-check-xiaomi-vla-evidence` volume. No training or public model upload is part of this follow-up.

[Public checkpoint](https://huggingface.co/XiaomiRobotics/Xiaomi-Robotics-1-VLABench/tree/f4986843002d86502e2e53079ca06d00a33abffc) · [Pinned source](https://github.com/XiaomiRobotics/Xiaomi-Robotics-1/tree/0dd7aef8dc87296246aae812a1f59ccb708e5546)

[Measured decision-window handoff](HANDOFF.md)
