# Reality Check learned-weights handoff

Updated for the 23:10 London decision on 28 November 2026.

**23:10 decision: no-go.** The only prospective release direction is a randomly initialised direct action model. The submitted adaptive policy and the other trained models below are historical evidence. Both new direct checkpoints failed the development placement and safety gates.

The comparison pins are adaptive code `c11228afb56e525935cc41873a57bb8172a947c1`, calibration `3aa6a607cc642162ffb4c6c0946070bb4abf1fed` and organiser pack `60b22acaa2deda6b93b18d8af04e178f62a7c561`. The live dashboard limits total HTTP `/act` time to 60 seconds per repetition. Native timings and an image-level smoke test cover separate parts of the release gate.

```mermaid
flowchart LR
  Data["Verify train parents and applied commands"] --> Fit["Fit and pin real weights"]
  Fit --> Offline["Load offline in judged runtime"]
  Offline --> Dev["Compare full motion phases on matched development starts"]
  Dev -->|Pickup, transfer and settled release on two task families| Test["Fresh transfer and all eight public checks"]
  Dev -->|Early miss or stop| Diagnose["Find first physical failure and fit a separate correction"]
  Diagnose --> Fit
  Test -->|8/8 public, safe transfer and time budget| Decision["Eligible for Vikkash's submission decision"]
```

## From-scratch direct policy

The policy fuses six RGB views, learned UTF-8 instruction embeddings and measured joint and gripper state. All six rows are produced by the trained tensor network, with a bounded joint output and absolute gripper output. No selected motion route, trajectory, stage controller or fallback contributes actions. The earlier 300/320 policies used the named `context()` router at `training/action_corrections/v2/model.py:40`; the previous trajectory heads and geometry-assisted variants also fail this release definition. [Direct model source](https://github.com/vikkash27/reality-check-hack/tree/212fa91278f6aaf878be694a6cd8fd5435005193/training/pure_vla)

The two first fits shared the same random parameter digest, model, preprocessing and 600 optimisation steps. The control sampled all 320 parents and 11,271 windows from the original and new verified teachers. The reviewed treatment sampled all 334 physical parents and 11,908 windows, adding 637 admitted windows from 14 physical layouts. The review input retained literal language, camera ordering and commanded-target labels. The [data-only handoff](https://github.com/vikkash27/reality-check-hack/tree/d62034b/training/action_corrections) describes the three independent partitions.

- Control checkpoint `458c373de283b412a0a250574e421ea1b5193a8586ed1c21d8051590199775b7`. Reviewed checkpoint `ec0da3dca9da5be27cb29e3dec2add2216b7e6a4b6a563746d382f169b2ab56a`. Actual fits ran on local Apple MPS with 417,298 trained parameters per arm. The reviewed model sampled 71,448 action rows. Exact checkpoint reload reproduced each model output.
- Both started all four consistent matched MuJoCo cases, settled **0/4** and triggered the force guard in all four. The original public seed 7688101 actually drew a washer, while the paraphrase requested a bolt. That run remains a separate contradictory diagnostic. A fixed bolt scene replaced it for the matched unfamiliar-language test.
- On that fixed scene, seed **7688105**, the control touched the right bolt at step 110, lifted it 163.25 mm, registered 202 bilateral lift samples and moved it in transfer. It stopped at **155.5 N** before release. The reviewed fit touched the right bolt at step 97, lifted it **0.90 mm**, recorded no bilateral lift, and stopped at **170.4 N**.
- The twin-nut contrast retained identical physical reset, current RGB and proprioception. All three goal views changed. The reviewed model changed its output by up to 0.00076 for the goal-only swap and 0.00064 for the unfamiliar instruction swap. This measures sensitivity. The trial did not touch the requested nut.
- Actual control was tested in native practice. The new Modal job first validates and prepares the existing hosted original-300 corpus in place. The local reviewed bundle upload was rejected by automatic approval review for lack of specific payload and destination authorisation. The wider Modal ablation remains blocked on this transfer. [In-place Modal job](https://modal.com/apps/vikkash27/main/ap-9i3yW8TiewyWdE3SO93Z2k)

## Historical standalone motion

The first release contains four conditional action heads trained on 20 successful, independently authored layouts and 5,294 applied commands. The offline v13 actual-weight check passed all ten organiser checks. One successful native episode reproduced over HTTP with 82 calls and 0.171 s cumulative request time. Its snapshot is publicly accessible, with all 26 files verified anonymously and the downloaded action matching the local action. [Experimental snapshot](https://huggingface.co/vikkash27/reality-check-learned-vla/tree/53d42fa11318e402e06095acba5933c661b6be5a) · [Motion workstream](https://github.com/vikkash27/reality-check-hack/tree/b5f9770cad0b93793ac1c28dc88b84313ac6efa6/training/action_corrections)

- Canonical final, learned initiated 16/16, picked up 3/16 and settled 2/16. Adaptive initiated 15/16, picked up 10/16 and settled 8/16. Learned triggered eight evaluator-side force stops. On unfamiliar paraphrases, learned initiated 16/16 and settled 2/16. Adaptive initiated 0/16.
- The wholly unseen ordered insert-and-place block settled 0/4 for both. On separate public controls, learned settled 0/4 versus adaptive 3/4.
- The expanded feedback head consumed all 300 selected parents and 63,024 nonoverlapping commands sampled in 10,504 windows. Original-only `c329d1aaa4f51dcc645b8eae923d7541f2f8a171325604c2f520399f59a7e472` settled 1/16 on final, 0/4 on public and 0/4 on the new M24 plus M36 assembly. Seven final cases stopped. The assembly started in all four cases and stopped before pickup.
- The matched original-plus-new fit consumed 320 parents, 11,271 windows and 67,626 labels. Its checkpoint `285d585ff3e2476ee89529e2e160a2e903decc36606f83f2baf57b44bf66570b` settled 0/16 on final, 0/4 on public and 0/4 on the new assembly. It initiated all 16 final cases and stopped in all 16. The same model and epoch selection were used in both fits.

The original-300 and original-plus-new checkpoints are both selectable in the separate expanded model revision. The exact v13 image passed all ten organiser checks for the default. Both variants reproduced their actions after independent anonymous download, with 15 files matching. [Expanded experimental snapshot](https://huggingface.co/vikkash27/reality-check-learned-vla/tree/d3941ba5d549e2d2f989cbee12c29740c632c312)

The separate phase-supervised fit `f965f31705a3f3549d85fefc103b0fd27889d6772d8e2c1d0eb29dc1d993b372` used 320 parents and 11,271 windows. It settled **0/8** on the fixed development panel against **1/8** for the previous checkpoint. It stopped in six cases. On the unfamiliar development bank it settled **0/8** with eight stops. The gates for fresh confirmation and eight public repetitions stayed closed. On washer seed 7792101, it hit the evaluator force guard at **163.5 N** on step **82** before target contact, with no measurable lift. The matched teacher lifted and placed the washer.

## MolmoAct2

The initial RTX PRO 6000 probe strict-loaded pinned 5.44B weights in the exact offline v13 runtime, produced a finite seven-channel local action prefix and verified three genuine supervised updates. Warm inference was about 0.30 s per call. A goal image swap changed the output, which establishes input sensitivity at this stage. Redistribution remains unverified on the tested main snapshot. An open author PR declares Apache-2.0 for the identical payload. [RTX probe](https://modal.com/apps/vikkash27/main/ap-3ZrOqi7D40Q9RUPqdorcAE) · [Licence PR](https://huggingface.co/allenai/MolmoAct2/discussions/2)

- The first B200 fit used 12 training parents and three grouped diagnostics with real 16-step starting prefixes. It updated the 577,564,448-parameter continuous action expert for 48 steps with a frozen BF16 VLM and FP32 expert. The fit took 65.2 s overall, reached 3.1–5.1 examples per second and peaked at 27.4 GB. The best checkpoint was selected at update 24. B200 was assigned after 3.04 s and no H200 fallback was needed. [B200 run](https://modal.com/apps/vikkash27/main/ap-l8ufGTC5YvcQg8nG28XQNv)
- The actual fitted prefix checkpoint reloaded on the judged RTX image. It started 6/6 matched trials, picked up 0/6, settled 0/6 and hit the evaluator-side force stop in all six. Adaptive settled 3/6. Earliest failures occurred before pickup, so faster inference alone does not address the failure. [Matched RTX trials](https://modal.com/apps/vikkash27/main/ap-eTGXPuK6Xz8z1aVRY2cVlA)
- The follow-up B200 completed 192 updates on 135 phase-aligned train windows and 101 grouped diagnostics from 21 distinct parents. Best diagnostic loss was 0.1000 at update 132, from 0.4894 initially. It used genuine source images and applied-action journals, including six named parents from the frozen raw shard. Worker time was 194.6 s and CUDA allocation peaked at 115.2 GB. The actual phase checkpoint is `1f0a670a0685fbc79a5028cc99d2bb7489507d5f573fcd957d1f598a973bc378`. An independent CPU read and the exact RTX evaluator verified that hash and rejected the stale local readback. Both identified checkpoints initiated 3/3 but picked up and settled 0/3. The prefix arm stopped on force and the phase arm crossed the right safety plane before pickup. Training and redundant evaluation jobs were closed after capturing that evidence. [Hash-verified comparison](https://modal.com/apps/vikkash27/main/ap-V1VDgWjx8qN9MHiLOVuhmb) [Phase-aware B200 run](https://modal.com/apps/vikkash27/main/ap-k3ZXbjg8UWuK4XsdAjeR5C)

## Perception and fallback checks

- The learned fastener detector added two settled twin-nut tray placements, **13/16 versus 11/16**, with the same motor executor. Both public controls passed. The replay reproduced all 36 action hashes. Peak force was 84.6 N. In the exact judged image, warm three-view inference was 20.6 ms p50. The useful change is source recall, which improved from 14/43 to 37/43 on the confirmation layouts. The fallback leaves release ownership separate from the independent action policy. [Detector handoff](../../training/fastener_detector/HANDOFF.md)
- GR00T N1.7 strict-loaded its 1,031 tensors in a development image and completed one supervised update. The exact v13 import fails with an incompatible Transformers configuration. Its public-Qwen processor adapter and UR action scaling remain unverified for motor use. [GR00T handoff](https://github.com/vikkash27/reality-check-hack/blob/98c17cc263981b13bc8fd317f23f0996fc93132c/training/groot_n17_preflight/HANDOFF.md)
- Xiaomi Robotics VLABench is an Apache-2.0 fallback under technical preflight. The native processor and action-normalisation check passed. Exact-v13 model construction raises `KeyError("default")` in the legacy Qwen RoPE registry. Its native Cartesian output still needs validated UR12e frame and gripper conversion. [Pinned public snapshot](https://huggingface.co/XiaomiRobotics/Xiaomi-Robotics-1-VLABench/tree/f4986843002d86502e2e53079ca06d00a33abffc)

## Data and parallel compute

The frozen training manifest SHA-256 `71cd7d2ebd87ca251868572531126a94360fcae76ddce4dae35bb20819a76077` lists 101 bolt, 99 washer and 100 fixture parents. The separate 12 validation parents and sealed scorecards stay outside fitting. The archive has 137,530 action rows, while the compact fit sampled 63,024 of them. Independently replaying the published loader on a mixed-family shard matched all six RGB streams, exact text sidecars and proprioceptive inputs for 207 sampled windows. All 3,072 raw actions in its six complete trajectories matched adjacent commanded-target differences with zero error. The loader audit and text sidecars are in team volume `reality-check-flux3-pilot` at `/experiments/learned-motor/scale-300-loader-audit-v1-9afde48883d2.tar.gz`.

Use funded compute aggressively in parallel for ready independent fits, data validation and exact runtime checks. Each allocation has one owner, a unique output, explicit parent membership, actual device and precision, and a recorded stop condition. Save cold start, worker runtime, peak memory and measured updates separately from queue time. Give the full robot placement and safety evidence priority over offline loss and slot availability.
