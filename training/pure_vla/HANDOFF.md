# Direct six-view action policy

**23:10 London decision, 28 November 2026. No-go.** The 320-parent control lifted and transported the bolt on a fresh instruction, then crossed the force threshold before a settled release. Neither the reviewed-data treatment nor its longer fit placed a part on the four coherent development starts.

## Model and data

The learning owner built ML-02-PURE from shared main `f9b931e`. The branch owns `training/pure_vla/`. A shared CNN encodes the three current and three goal RGB images, in wrist/left/right order. A trainable embedding and text convolution encode arbitrary instruction tokens. The model fuses the six image encodings, their three paired differences, text and the six measured joint positions and gripper opening. It directly emits six rows of commanded-target increments and absolute gripper openings. All 417,298 trainable parameters started at random. A tanh joint head scales each increment to 0.05 radians and a sigmoid head bounds the gripper. The entire inference path is visible in [model.py](model.py) and [participant.py](participant.py).

Successful MuJoCo teacher demonstrations supplied every action label. The images carry no simulator state. The original 300 parents comprise 101 bolt, 99 washer and 100 fixture examples. The fit used up to 36 sampled windows spanning each full successful trajectory. Some trajectory steps fall outside those windows. The 20 additional teachers replayed successfully. The reviewed 637 windows came from 14 further physical layouts, with siblings kept together. Phase labels only affect training sample selection. Half of each batch cycles all windows and half samples by phase. The archived raw phase strings include a missing-label bucket. There is no separate, validated recovery score.

The frozen original index is `71cd7d2ebd87ca251868572531126a94360fcae76ddce4dae35bb20819a76077`. All twelve development parents and sealed evaluation families were excluded from training. The local compact data manifest SHA-256 is `33e9a45030675c5489d82d833f8c3aafcc561492d97b7867980471898bf06f9e`. See the preparation source on branch `learning/action-corrections`, commit `c6431d6`. Partition and row-metadata hashes are in the reports below.

## Trained weights

| Experiment | Full physical layouts | Unique windows consumed | Updates × batch | SHA-256 | Evidence |
|---|---:|---:|---:|---|---|
| Local control | 320 | 11,271 | 600 × 128 | `458c373de283b412a0a250574e421ea1b5193a8586ed1c21d8051590199775b7` | [Fit report](evidence/local-control-600.json) |
| Local reviewed | 334 | 11,908 | 600 × 128 | `ec0da3dca9da5be27cb29e3dec2add2216b7e6a4b6a563746d382f169b2ab56a` | [Fit report](evidence/local-treatment-600.json) |
| Local reviewed, longer | 334 | 11,908 | 2,400 × 128 | `bd54debbf0b4557d8ea66f55070f2b9b281b8e88b6e83cc2ee290aa588b0b697` | [Fit report](evidence/local-treatment-2400.json) |
| Modal original | 300 | 10,504 | 1,200 × 128 | `093539de0c5633194670ddb1399b03bbd2d8956c574f8a2d0995d84199b58cfb` | [Fit report](evidence/b200-fit.json) |

All three local fits shared seed 78211, initial parameter hash `ecd6e7748ce1b88bc9138b81fd288f6da189770dde1dc3867b879e5a4f70a009`, training-only normalisation and FP32 PyTorch 2.11.0 on Apple MPS. The local 600-step fits took 23.02 s and 21.66 s. The longer fit took 84.49 s. All four fits did a separate 65-update, 12-window wiring test, reinitialised, then trained and reloaded their exported weights. Each local checkpoint lives in the corresponding ignored `.local/pure-vla/` directory in this branch's managed worktree.

## Cloud fit and reproduction

CPU sandbox `sb-ixOwNsYacyCfmgaPolMefp` regenerated the original 300 from the signed-off index already in private Modal volume `reality-check-flux3-pilot`. It checked each shard, journal and actual commanded target difference. The GPU was requested after CPU preparation finished. Sandbox `sb-TVgtv24VCJSJSqbf3isA2j` ran PyTorch 2.14.1+cu130 on an actual NVIDIA B200. The 1,200-update timed loop took 3.116 s, with 49,293 sampled windows/s, 318,600,192 peak allocated bytes and 25.83 s including its training-process setup. The 145.05 s client measurement also covers accelerator provisioning. The two-stage job took 248.18 s. The GPU component at the standard B200 list rate would be $0.045 for the measured training-process time or $0.252 if applied to the entire GPU provisioning-and-run interval. These are estimates. Billing and applied workspace credits were unavailable at handoff. [Launch receipt](evidence/b200-launch.json) · [Modal run](https://modal.com/apps/vikkash27/main/ap-9i3yW8TiewyWdE3SO93Z2k) · [Modal pricing](https://modal.com/pricing)

The private original checkpoint lives under `runs/pure-vla-346f02e587/trained/model.pt` on that volume. The new derivative remained in the same cloud volume throughout. Automatic approval review rejected the separate compact camera/action bundle upload. The local MPS runs consumed those additional windows. Only trainer and preparation Python source went to Modal.

In the checked-out repository, these commands reproduce the three training routes. `DATA` points to the locally audited `pure-data-v1` directory. Every command requires a fresh output directory.

```sh
python -m training.pure_vla.fit "$DATA" "$OUT/control" --parts original300 new20 --steps 600 --device mps
python -m training.pure_vla.fit "$DATA" "$OUT/treatment" --parts original300 new20 reviewed --steps 600 --device mps
python -m training.pure_vla.fit "$DATA" "$OUT/longer" --parts original300 new20 reviewed --steps 2400 --device mps
python -m training.pure_vla.launch training/pure_vla/remote_prepare.py "$OUT/modal" --gpu B200 --steps 1200
```

## Development decision

The four coherent, preregistered development starts used seeds 7688102–7688105. One earlier row, 7688101, described a threaded fastener while scoring a washer. Keep that separate as a conflicting-instruction diagnostic. All tested checkpoints emitted actions on new wording. On the three local fits, none reached a verified placement on the four coherent starts, and all twelve trials crossed the evaluator's 150 N force threshold. The matched 320-parent control contacted two targets, with one bilateral lift and transfer. The 334-parent treatment contacted one target and secured none. The longer treatment contacted one target and secured none. A near/far goal swap changed the reviewed model's action by at most 0.000764 radians on the six joint channels, and swapping the instruction changed it by 0.000645. Neither establishes correct grounding.

The local organiser self-test ran the actual 320-parent weights through the separate SDK adapter and returned ALL PASS, including a valid six-row action on real step-zero JPEGs. The optional FastAPI example was skipped. `make check` also passed (261 tests, 40 skips) on the unchanged shared scaffold. [Organiser self-test](evidence/organiser-control-selftest.txt)

**Decision path.** Verify the action contract, check independent target contact, then require secure lift, transfer and released placement in two distinct development families before spending sealed or official evaluation starts. The local candidates failed at contact or release and triggered force limits. The official and pretrained comparators supply historical evidence. The prospective release remains restricted to ground-up trained action weights.

## Completed cloud and closed-loop checks

| Model | Initiated | Correct contact | Bilateral lift and transfer | Settled placement | Stops |
|---|---:|---:|---:|---:|---|
| 320-parent control, 600 updates | 4/4 | 2/4 | 1/4 | 0/4 | Four force crossings |
| 334-parent reviewed, 600 updates | 4/4 | 1/4 | 0/4 | 0/4 | Four force crossings |
| 334-parent reviewed, 2,400 updates | 4/4 | 1/4 | 0/4 | 0/4 | Four force crossings |
| 300-parent original, B200, 1,200 updates | 4/4 | 1/4 | 0/4 | 0/4 | Three force crossings and one right workspace-plane stop |

The B200 fit ran in a different Torch version and used its own random initialisation. Its training data and update count also differ. It is a separate baseline. A development-only two-row feedback check on the 320-parent control again transferred the bolt and crossed 163.98 N before release. Six rows per call on the identical start crossed 155.50 N. The shorter prefix took 0.740 s of local native act time versus 0.252 s. Sealed transfer and eight-public release checks were held back. No checkpoint was promoted or submitted. [Per-case development scorecard and source digests](evidence/development.json)

The cloud model ran on the exact v13 CUDA image on an NVIDIA RTX PRO 6000 Blackwell Server Edition, with external networking blocked and existing volume materials read-only. Load took 0.420 s. The first full six-JPEG act took 11.965 s. Over the next 199 calls, warm median/p95 was 10.64/10.95 ms. Two hundred identical observations, equivalent to six actions per call for the full 1,200-step horizon, took 14.089 s in total including cold call, camera decoding and output JSON serialisation. Full HTTP transport, engine dispatch and changing image content were outside this timing measurement. Peak Torch GPU allocation was 35,563,520 bytes. The dashboard live limit is cumulative 60 s per repetition under rules v8. The participant pack's 90 s is historical. [Measured RTX report](evidence/rtx-latency.json) · [RTX run](https://modal.com/apps/vikkash27/main/ap-8Z7QS3H1Ka1nfceWMmKy0P)

The team requested deliberate parallel compute. The two matched local fits, longer local diagnostic, in-place CPU data verification and separate cloud training/evaluation ran as their inputs became ready. H200 remained available as a fallback. The B200 allocation completed without a duplicate training reservation.

## Physical replay on the judged GPU

The independent B200 fit completed four terminal trials on the judged RTX PRO 6000 Blackwell Server Edition with v13 CUDA inference and MuJoCo EGL rendering. The simulator pack was `60b22acaa2deda6b93b18d8af04e178f62a7c561`. Its frozen four-case evaluator SHA-256 was `a3f400396882ae4cc04850b0a0173b432f6908edea89dec3e26b5df72ba6680a`. The sandbox had no external network. The four starts used the same configured rooms, seeds and task descriptions as the Mac trials. All four initial physics and JPEG hashes differed across platforms. Comparisons within each runtime use the recorded reset hashes. [GPU terminal report](evidence/rtx-terminal.json) · [Provider receipt](evidence/rtx-terminal-launch.json) · [Modal run](https://modal.com/apps/vikkash27/main/ap-JWmY6n9mIrcTXtIgadX9HW)

| Development seed | Initiated | Correct contact | Secure pickup / transfer / placement | Stop step | Peak TCP force | Cumulative native policy time |
|---|---|---|---|---:|---:|---:|
| 7688102 fixture | Yes | None | 0 / 0 / 0 | 94 | 163.89 N | 11.771 s with cold first call |
| 7688103 nearer nut | Yes | None | 0 / 0 / 0 | 125 | 153.49 N | 0.113 s |
| 7688104 washer | Yes | None | 0 / 0 / 0 | 88 | 151.68 N | 0.091 s |
| 7688105 bolt | Yes | Step 75 | 0 / 0 / 0 | 83 | 152.78 N | 0.095 s |

At each stop the largest measured contact normal was between a gripper pad and the table. The cloud worker acquired a single GPU and loaded the saved checkpoint in 0.219 s. Queue plus execution took 355.42 s. **No-go** for release. None of the four physical trials reached a safe lift. The pure-model lane has no official score.
