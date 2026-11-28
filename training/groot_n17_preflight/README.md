# GR00T N1.7 private preflight

Task ML-03 belongs to Vikkash Sureshkumar as integration sponsor. This isolated workstream starts at f9b931e, owns only `training/groot_n17_preflight/`, and uses branch `learning/groot-n17-preflight`. The team explicitly authorised deliberate parallel compute, with one named independent GPU job per worker and immutable outputs.

The public checkpoint is `nvidia/GR00T-N1.7-3B@373d34e2723d928870157d07dc216a19a624b5bb`. Its index reports 3,144,016,000 parameters and 6,910,361,856 tensor bytes. The strict-loaded model measured 3,455,180,928 unique parameters, so the index parameter count is retained as metadata rather than a measured count. The source is `NVIDIA/Isaac-GR00T@708617f5716c63fc0a327391492ea2b91977ae90`. Both source and tensor identities are recorded in `evidence/provenance.json` and `evidence/staged-inventory.json`.

The GR00T checkpoint has an explicit NVIDIA Open Model License that permits redistribution subject to its terms and notices. The code uses Apache-2.0. The public processor candidate `Qwen/Qwen3-VL-2B-Instruct@89644892e4d85e24eaac8bacfd4f463576704203` declares Apache-2.0 in its model card. The GR00T source's original `nvidia/Cosmos-Reason2-2B` dependency is gated. Normal authenticated access to its configuration was denied. No gated model files were downloaded. The proposed adapter constructs the architecture using the public Qwen configuration and strictly loads every tensor from the public GR00T snapshot. Processor equivalence to Cosmos has not been established.

## Judged runtime check

An offline CPU sandbox using the actual pinned rc-policy-v13 AMD64 image measured the first native import failure. GR00T's model dataclass raises `TypeError: non-default argument 'diffusion_model_cfg' follows default argument` under Transformers 5.22.2. The separate Qwen3-VL module imports in that image. The evidence preserves complete versions and traceback. This is a measured source incompatibility and precedes model loading.

The private development smoke retains the judged image's Torch and GPU stack, and builds a separate image with Transformers 4.57.3 and Diffusers 0.35.1 from upstream requirements. The pure source copy is kept outside Git. GR00T tensors and the public processor are staged by a networked CPU worker. The GPU worker blocks network access and mounts that snapshot read-only. Model outputs and any update artifact go to a distinct experiment volume.

## UR12e smoke semantics

A successful training-only trajectory supplied by the independent action worker contributes one window. Its inputs are the three current and three goal RGB views, measured six-joint position and absolute gripper, and instruction. Goals are appended in a declared camera order through the public Qwen multimodal prompt. GR00T's native schema has no separately trained goal-photo field, so the smoke checks goal-swap sensitivity explicitly.

Embodiment ID 10 is the upstream custom-embodiment slot. A new seven-channel adapter puts measured joints divided by 2 pi and gripper mapped to [-1,1] in the first state channels. Targets use six commanded-target increments divided by 0.05 radians and an absolute gripper mapped to [-1,1]. The real sixteen-step prefix is masked, with all padded action dimensions and time rows excluded from the supervised loss. The bounded actuator conversion returns one to sixteen rows with legal increments and absolute opening. These scales define a new adaptation objective. They establish no pretrained UR12e calibration.

The private update changes only the native action decoder's final bias tensor. An update artifact is a training smoke. Robot pickup, settling, safety or held-out skill competence require a trained adaptation and closed-loop evaluation.

## Commands

Use the existing Modal Python environment and the authenticated team workspace. Clone the exact upstream source under `.local/groot-n17/source` and provide the verified training window at the paths used by the launcher.

```sh
GIT_LFS_SKIP_SMUDGE=1 git clone --no-checkout https://github.com/NVIDIA/Isaac-GR00T .local/groot-n17/source
git -C .local/groot-n17/source fetch origin 708617f5716c63fc0a327391492ea2b91977ae90
GIT_LFS_SKIP_SMUDGE=1 git -C .local/groot-n17/source checkout 708617f5716c63fc0a327391492ea2b91977ae90
python -m training.groot_n17_preflight.stage_modal
python -m training.groot_n17_preflight.runtime_modal
python -m training.groot_n17_preflight.smoke_modal
python -m unittest training.groot_n17_preflight.test_adapter
```

The input checkpoint licence, NOTICE and all public tokenizer files stay alongside their tensors on the private team volume. Any future public derivative must retain the NVIDIA agreement and notice, identify the Qwen processor, and include the required NVIDIA Cosmos attribution.

[Public checkpoint](https://huggingface.co/nvidia/GR00T-N1.7-3B/tree/373d34e2723d928870157d07dc216a19a624b5bb) · [Pinned source](https://github.com/NVIDIA/Isaac-GR00T/tree/708617f5716c63fc0a327391492ea2b91977ae90) · [Public processor](https://huggingface.co/Qwen/Qwen3-VL-2B-Instruct/tree/89644892e4d85e24eaac8bacfd4f463576704203)

[Measured preflight and team handoff](HANDOFF.md)
