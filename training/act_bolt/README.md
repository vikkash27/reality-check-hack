# DEX-12 single-task ACT

Predeclared standalone run on the exact parents in parents.json. The validation set contains four disjoint parents. Optimiser, normalisation and gradient updates see training parents only. Every sample begins on a real decision JPEG, uses three current RGB cameras at 192×108, seven measured proprioceptive values, and eight contiguous 20 Hz rows. Targets are differences in successive commanded joint positions and the recorded absolute gripper command. Inference consumes the first four predicted rows per call.

Genuine LeRobot 0.7 ACTPolicy, ImageNet ResNet18 fine-tuned end to end, 256-wide transformer with four encoder layers, one decoder layer, eight heads, feedforward width 1024, CVAE with two encoder layers, latent size 32, KL weight 1. AdamW, batch 24, head LR 0.0001, backbone LR 0.00001, weight decay 0.0001, gradient clip 1, fixed seed 18371. Sample all training windows by random permutations. Target 10,000 updates. Single RTX PRO 6000 sandbox with a hard 6,600-second lifetime and no retries. Stop the fit by 6,300 seconds so the final checkpoint can be verified.

Export at steps 100, 500, 1000, 2000, 4000, 6000, 8000, 10000 and at the time cap. Select minimum mean per-parent, train-standardised absolute error on the full eight-row validation chunks. Break ties in favour of the earlier checkpoint. Physical evaluation seeds are excluded from selection. First step-100 export goes to evaluation as a pilot. The FLUX hybrid needs a separate allocation and physical evidence to proceed.

## Use the selected private checkpoint

The Modal volume is `reality-check-flux3-pilot` in environment `main`. The three required snapshot files live together under `runs/act-bolt/standalone01a/step-10000/`. The model SHA-256 is `520a842a76111cd40dc9ce1745bc9d41564c8865caf3153bcf307ca6ffc16443`.

The matching Python participant pack is `runs/act-bolt/source/2dd26b239ee9e7d9c9651623a97a83ad77bc3b05.zip`. The runtime supplies its dependencies. The pack receipt lists source file digests, dependency names and the runtime lock digest in [source-pack.json](evidence/source-pack.json). Load the model using the participant entry `training.act_bolt.participant:Participant`. It reads the three files from `/weights` or the explicit local `RC_WEIGHTS_DIR` and predicts eight rows, returning the first four.

Recreate the source pack and run scoped verification from this repository:

```sh
python -m training.act_bolt.pack /tmp/act-bolt-source.zip 2dd26b239ee9e7d9c9651623a97a83ad77bc3b05
python -m unittest training.act_bolt.test_data -v
ruff check training/act_bolt
```

In a clean checkout of the pack with the organiser self-test scripts and pinned judged image, verify the actual private snapshot:

```sh
HF_HUB_OFFLINE=1 python scripts/selftest.py --weights /weights
```

The eight development scores and corresponding training losses are in [progress.json](evidence/progress.json). The step-100 pilot and selected checkpoint both returned `ALL PASS` in the network-blocked RTX PRO 6000 environment. The [final self-test](evidence/selected-selftest.txt) measured a 0.6 s fresh load and a 977 ms first call. For 100 warmed calls the in-process p50/p95/p99 were 10.33/10.70/11.66 ms, including JPEG decode and action serialization to Python objects. HTTP transfer time is outside that measurement. Six independent packet checks matched every resized RGB byte, normalised state/image tensor and dispatched first-four action value. [Timing](evidence/done.json) · [packet parity](evidence/packet-parity.json)

## DEX-12 handoff

Learning owner, CORE lane. Input was `75ad4f5`. The tested fit and participant source are pinned at `2dd26b2`. The canonical index SHA-256 is `71cd7d2ebd87ca251868572531126a94360fcae76ddce4dae35bb20819a76077`. Source and replay checks yielded 3,942 eligible eight-row training windows from 101 parents and 161 development windows from four parents. The final v3 manifest SHA-256 is `328b1e53fc911c77afd38cdc4b3d067e8ea899b7f8ef49f7e287db4f2b49d4f3`.

The single RTX PRO 6000 performed 10,000 updates of batch 24. Its sandbox ran for 356.6 seconds, including startup and final checks. The validation-selected step-10,000 checkpoint achieved a parent-weighted eight-row standardised MAE of 0.1910, down from 0.8119 at initialization. Joint MAE was 0.002221 rad and absolute gripper MAE was 0.01975. Visual backbone, proprioception projection and output head all had nonzero gradient and retained parameter changes on the first update. Modal reported $0.3355 across the fit and three CPU sandboxes when queried. Pricing the full observed sandbox lifetimes at their maximum compute allocations gives $0.4517. [First update](evidence/fit.json) · [app-attributed billing and durations](evidence/usage.json)

**Held-out diagnostics.** Each of the 161 fresh calls contributed the first four dispatched rows. Phase is the teacher's diagnostic at that call. Below are window-weighted means across all four parents.

| Method | Joint MAE, rad | Absolute gripper MAE |
|---|---:|---:|
| Selected ACT | 0.002322 | 0.01731 |
| Nearest training window by normalised measured state | 0.003116 | 0.03727 |
| Constant training-median command | 0.005629 | 0.44720 |

Ordinary approach and descent had first-four joint MAEs of 0.00387 and 0.00532 rad over 39 and 10 calls. In 12 close calls the joint MAE was 0.00011 rad and the gripper MAE was 0.0979. Head-first approach, descent and close accounted for another 11, four and five calls. With a closed-command threshold of 0.5, the first teacher/predicted closure ticks were 96/96, 60/60, 66/66 and 186/192. These timings use only the first four rows at fresh teacher decision calls. At 20 Hz the last difference is 0.30 s.

Training windows ranged from 28 to 69 per parent, median 38. Ordinary plus head-first approach accounted for 1,076 windows, descent for 350, close for 428, transfer for 1,000 and retry for two. Exchanging all three synchronised RGB views between development parents while holding each measured state fixed increased eight-row standardised error from 0.1910 to 0.6513. The model uses the images. The exchange also changes phase and layout cues. Per-parent counts, every phase's first-four errors, near-close command traces, baseline controls and RGB exchange results are in [diagnostics.json](evidence/diagnostics.json).

**Physical result.** The independent evaluation owner ran the selected ACT pickup with a frozen geometric transport handoff on 16 fresh M30 resets. It achieved seven first-pad contacts, four two-pad contacts, two 55 mm two-pad lifts and two completed placements, both on leaning bolts. The champion completed 14/16. Mean scores were 10.26 and 86.50 respectively, with six protective stops for ACT and one for the champion. The earlier step-100 pilot diverged from the recorded bolt-relative pad position by over 20 mm at steps 7, 3 and 3, before the teacher's first close on every calibration reset. Approach and acquisition failures occur even though teacher-forced closure timing is often accurate. Retain the champion. This benchmark measures the ACT pickup and geometric transport combination. [Matched evaluation at the frozen revision](https://github.com/vikkash27/reality-check-hack/blob/c713d2b/evaluation/challengers/act_bolt/evidence/selected/summary.json)

The standalone branch is ready as the reference for the separately owned hybrid experiment. Any comparison should retain these exact parents, decision windows, input cameras, measured state, action encoding, returned four-row cadence, selection rule and physical handoff.
