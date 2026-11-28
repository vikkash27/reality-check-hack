# ML-03 learned fastener detector

**Status** Trained and tested in offline practice. The candidate is a perception component. Keep the published adaptive policy frozen. The narrow motor check tested a proposal fallback with the existing executor, while the independent learned-action workstream owns the next standalone controller.

- **Owner** Vikkash Sureshkumar, core learning coordination.
- **Input code** `f9b931eecc4407231d894b8780c8025e2bca1522`.
- **Owned paths** `training/fastener_detector/`.
- **Training source** `b914cca9545fcb07506fb1c2e929348a3df84221`.
- **Frozen comparison** Adaptive source `c11228afb56e525935cc41873a57bb8172a947c1` and numeric calibration `3aa6a607cc642162ffb4c6c0946070bb4abf1fed`.

## Model and data

The 439,721-parameter segmenter trained from random initialisation. Its single-image inputs are RGB and camera identity. Outputs provide masks, family, metric size, axis elevation, symmetry-reduced yaw and height. No external pretrained model was used. The fit used 144 parents with 540 views, and model selection used 36 parents with 138 views. The original and confirmation holdouts each have 48 layouts and 180 views. Room, four-part asset grouping and nonneutral finishes are separated from training. Parked-arm probe frames stay with their parent. Masks, settled metric poses and visible instance counts come from the organiser engine, and labels are only used for training and scoring.

The staged safetensors has SHA-256 `c81dc194c86421b5f79bd73244b13772b13f5ef5f2df6360a5b40f8f53571929` and contains 1,773,740 bytes. It was produced by an offline RTX PRO 6000 run in the pinned AMD64 v13 image. Epoch 28 achieved development Dice of 0.880 bolt, 0.899 nut and 0.920 washer. The worker fit took 75.5 s, peaked at 1.22 GB CUDA allocation and cost about $0.08 at the observed compute rates, excluding scheduling and storage. The client observed 415 s from sandbox creation to exit. The checkpoint reloaded strictly from its local file and repeated predictions identically in native practice. [Training job](https://modal.com/apps/vikkash27/main/ap-VA2YhjUPu4D0dAxsjHkN2a) · [Training record](evidence/training.json)

## Exact judged-image detector reload

A second network-blocked sandbox reloaded the same checksum under the pinned v13 image and predicted all 180 primary holdout views. The three-view path includes JPEG decoding and mask post-processing. Model load was **238 ms**, cold three-view inference **3.12 s**, and warmed inference **20.6 ms p50 / 22.5 ms p95**. CUDA allocation peaked at **93.5 MB**. An identical repeated input produced exactly the same predictions. Discrete primary right-view recall and false-proposal counts agreed with the independent native CPU run. This measures detector inference. The paired terminal simulation separately measures the native policy path. [Offline reload](https://modal.com/apps/vikkash27/main/ap-wrHs50lsZ8Rj0P4rlWhvlH) · [Runtime record](evidence/runtime.json)

## Proposal recall and pose errors

The unfiltered original holdout improved home right-camera target recall from 13/44 to 37/44, while false proposals increased from 0.71 to 1.19 per frame. This missed the motor test gate. A filter selected only on the 36 development home frames passed on a new confirmation set.

- On confirmation, correct target proposals increased from **14/43 to 37/43**, including **7/15 to 14/15 bolts**, **4/14 to 12/14 nuts** and **3/14 to 11/14 washers**. Overall matched instances increased from 51/179 to 155/179.
- False proposals decreased from **0.90 to 0.65 per right frame overall**. The filter removed 19 false proposals from this same checkpoint on the same confirmation set without dropping any of the 155 matches. The new-finish subgroup still had more false proposals than geometry, 0.88 vs 0.65 per frame, alongside 20/25 visible correct targets vs 0/25.
- On the neutral subgroup, the detector improved target recall from 14/18 to 17/18, with fewer false proposals. Thirty-six of the 43 visible targets had a confirmed proposal within 45 mm planar error.
- On matched confirmation right-view instances, the detector averaged **6.8 mm size error**, **12.9° axis elevation error**, **28.0° yaw error** when the true axis was sufficiently horizontal, and **11.4 mm planar centre error**. Geometry and the detector match very different subsets, so their conditional average errors do not isolate measurement quality. The detector’s yaw and size regressions are insufficient evidence to replace wrist refinement.

[Per-family and per-view metrics](evidence/proposal-results.json) · [Frozen development filter](evidence/dev-filter.json)

## Paired terminal practice

The post-filter passed the preregistered screen. The motor test kept the adaptive actuator, registration, departure checks, destination checks and wrist-refinement path fixed. It offered learned proposals only for a nearer/farther nut-to-tray request where the original step-zero inventory had fewer than two eligible nuts.

- **13/16** twin-nut placements succeeded with the fallback versus **11/16** with the frozen inventory. Two fresh nearer-nut cases changed from zero to 93.71 and 97.23 points. Both parts lifted more than 158 mm and reached the requested tray released and at rest.
- Both arms passed the two separate public controls. No wrong-object moves greater than 10 mm or protective stops occurred. Peak simulated TCP force was **84.6 N** with the fallback and **52.2 N** with the frozen arm. Native cumulative policy time stayed below 0.37 s in all repetitions.
- Repeating all 36 rollouts reproduced every reset and applied-motion hash. Full HTTP act time and undisclosed tasks were outside this simulator check. The two recovered placements establish a narrow perception gain for the twin-nut route. They do not measure whole-task transfer.

[Per-case terminal outcomes and hashes](evidence/terminal-results.json)

## Artifacts and compute handoff

Keep checkpoints and data in the private team volume `reality-check-flux3-pilot`. Training artifact `/experiments/fastener-detector/fastener-fit-eac63ecd9dfe/fastener_detector.safetensors`. The dataset archive paths, counts and hashes are in [datasets.json](evidence/datasets.json). Three independent native sample re-renders reproduced 54 file hashes. The repository preflight, scaffold self-test `ALL PASS` and 283 unit tests with nine skips passed against the pinned practice engine.

Use independent data, training and evaluation jobs in parallel when their inputs and ownership are ready. Give each Modal job its own identifier, pins and outputs, allocate one GPU worker per experiment instance, and distinguish queue time, measured compute and package qualification. Keep the official submission and previous calibration immutable while comparing the standalone learned-action candidates.
