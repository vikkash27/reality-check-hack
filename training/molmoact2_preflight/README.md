# MolmoAct2 bounded preflight

ML-03 is owned by the learning workstream, with Vikkash as integration sponsor. Input main is f9b931e. This isolated task owns training/molmoact2_preflight and private experiment outputs. Its deliverable is an actual pretrained-model GPU inference and action-output parameter update, with an explicit UR12e adapter and reproducible evidence.

Model allenai/MolmoAct2 is pinned to e432d85f6e039edca44afb93c262f3084ab72a9c. Source allenai/molmoact2 is pinned to 6070080a20321b4f498ab30f28e1d09ac465edb7. The public model snapshot has no licence file or licence metadata. The source repository's Apache licence covers the released repository, and a grant covering the separate weights and tokenizer remains unestablished. Model assets stay private while this is investigated.

The model receives six images in current wrist, left, right then goal wrist, left, right order. Its native API has an image list and language task, with no dedicated goal-image field. The probe describes those roles in the prompt and measures a goal-camera-order intervention under the same sampled noise. A nonzero change establishes sensitivity to the supplied goal pixels, while successful task interpretation requires held-out closed-loop evidence.

A new explicit normalization tag uses measured six-joint position and gripper state. Output uses six commanded-target increments bounded to ±0.05 rad and an absolute gripper opening in [0,1], with a four-step horizon. Bounds come from the event contract. They replace the source embodiment scales for this experiment. Applying those scales to pretrained output does not establish UR12e calibration or skill.

The update uses one real training-only successful teacher episode from the independent action-corrections workstream. JPEGs and measured state are aligned at frame zero. The four target rows are the actual applied commanded-target differences and absolute gripper from that episode. Only the existing action expert's final linear projection changes for three gradient steps. All visual, language and action-transformer weights stay frozen. This is a parameter-update feasibility test, with no generalization claim.

A CPU worker stages and checks all public model files under an immutable revision path. A separate RTX PRO 6000 worker loads from read-only /weights, disables networking and writes under /scratch in the exact v13 policy image. Compatibility changes and failures are recorded. Inference, training and any closed-loop qualification are reported separately.

The user prefers deliberate parallel compute within available Modal credits. Each experiment has one named GPU job at a time, unique outputs and explicit ownership. This lane runs independently of detector evaluation and the standalone small-policy experiment.

```sh
python -m training.molmoact2_preflight.stage_modal
python -m training.molmoact2_preflight.launch /absolute/sample /absolute/result
```
