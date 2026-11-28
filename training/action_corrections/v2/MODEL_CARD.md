---
language: en
license: apache-2.0
tags:
- robotics
- reality-check
- behavior-cloning
- experimental
---

# Reality Check standalone feedback action model v2

Two new standalone supervised action checkpoints fitted from the original frozen 300-demo selection and a matched original-plus-20 comparison. Both checkpoints are experimental no-go results. The existing adaptive release remains the recommendation.

The 158,282 trainable parameters map six live current/goal RGB reductions, original-instruction context categories, measured joint/gripper state and elapsed step to six 7-channel actions. The network is 1107→128→96→42 with ReLU hidden layers. The candidate emits its own actions without a scripted manipulation dispatcher. Inference executes four-action prefixes, caps each joint increment at 0.018 rad per 50 ms step and predicts absolute gripper opening in [0, 1]. The simulator screens enable force and protective stops.

## Exact training membership

The original-only checkpoint uses all 300 selected successful train parents from scale-public/v1/index.json at SHA25671cd7d2ebd87ca251868572531126a94360fcae76ddce4dae35bb20819a76077, comprising 101 bolt, 99 washer and 100 fixture demonstrations. The selected archives contain 137,530 action steps. This fit consumed 10,504 sampled before-action windows and 63,024 distinct six-step applied action labels. The 12 validation parents and sealed scorecards supplied no fitting data. Literal original instructions are retained in provenance and mapped to task/order categories by the runtime text parser.

The matched plus20 checkpoint uses the same model, seed, optimizer and 45 epochs, adding 20 disjoint successful fresh teacher parents and 767 newly observed within-episode windows. Total consumption is 320 parents, 11,271 windows and 67,626 action labels. Reexecuting each new teacher reproduced the original command targets, actual applied actions, measured states and physics hashes exactly. Failed teacher motions supplied no successful imitation labels.

Both models start from fresh random initialization. Training used CPU, AdamW, seed7219, batch256, learning rate0.0012 with cosine decay, and took 4.89 seconds original-only and 4.71 seconds plus20. NumPy inference matched Torch within 1.9e-8. The actual applied action labels are six changes in the commanded joint target in radians plus absolute gripper opening, with all channel conventions checked.

## Measured terminal results

On the 16 frozen final layouts, original300 initiated 8, picked up 1 and correctly released/settled 1 part, with 7 stops. The plus20 model initiated 16, picked up 1 and placed 0, with 16 stops. The frozen adaptive comparison placed 8/16 with 0 stops. On 4 public controls, both learned models placed 0/4, against 3/4 adaptive. Original300 had 3 public stops and plus20 had 4.

The separate four-layout unseen ordered M24 bolt insertion plus M36 nut seating block changes the original M16/M30 fixture geometry and adds a washer decoy. Both learned fits initiated 4/4, picked up 0 and assembled 0, with 4 stops each. The adaptive dispatcher initiated 0/4 on those instructions. Initiation therefore does not establish successful manipulation.

The first model completed 0/8 development trials; plus20 completed 1/8. No endpoint score or final labels were used to fit or tune these checkpoints. The added data expanded initiation and lowered training loss but worsened held-out safety and completion. These results reject promotion.

## Offline use and variants

The default checkpoint is original300. The independently fitted expanded checkpoint is in plus20/. Both load through the same runtime source and have separate checksums, configs and training provenance.

```sh
OPENBLAS_NUM_THREADS=1 python run_inference.py observation.json --variant original300
OPENBLAS_NUM_THREADS=1 python run_inference.py observation.json --variant plus20
```

For persistent SDK serving, use learned_feedback.participant:LearnedFeedbackPolicy from the source export. Set RC_FEEDBACK_VARIANT=plus20 to explicitly select the expanded checkpoint. The default is original300. Models load locally from /weights; writes and temporary files belong in /scratch under the competition runtime.

The snapshot redistributes new model tensors and inference code only. Organiser RGB, meshes, rooms and SDK are excluded. Unknown instruction contexts abstain. These action models have inadequate safety and generalisation for competition release or real-arm use.
