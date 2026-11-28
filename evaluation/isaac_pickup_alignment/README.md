# DEX-17 · Does the native pickup detector transfer to Isaac RGB?

The grey-kit champion commanded an approach on **4/4 native MuJoCo resets and 4/16 matched Isaac appearances**. The 16 Isaac observations reuse the same four parents. All three cameras could see the target on every reset. The smallest target silhouette IoU across current and goal views was **0.99914**, while changing illumination and table material could make the detector lose the target or reject the tray. This is a static first-request test.

| Renderer and appearance | Target found | Approach commanded | M30 bolt aim error, mm | M33 washer aim error, mm |
|---|---:|---:|---:|---:|
| MuJoCo, participant grey target | 4/4 | 4/4 | 26.8, 28.6 | 0.60, 0.69 |
| MuJoCo, brass target, original table | 4/4 | 4/4 | 29.5, 49.5 | 0.18, 0.24 |
| Isaac, warm light, wood table | 4/4 | 0/4 | 91.9, 63.2 | 13.58, 22.36 |
| Isaac, warm light, slate table | 4/4 | 0/4 | 95.2, 103.6 | 13.41, 22.18 |
| Isaac, cool light, wood table | 4/4 | 4/4 | 41.0, 54.6 | 0.48, 0.66 |
| Isaac, cool light, slate table | 0/4 | 0/4 | Both missing | Both missing |

Aim error measures the first controller estimate against the true part centre in XY. Warm-light estimates remained in the executor when it declined to move. The two bolts stood on their heads and their shank axes projected within 0.1 mm of the body-centre XY. The washers lay flat. Bolt seeds end in 00 and 02, washer seeds in 01 and 03. Full seed range used was 98175000–98175003, transfer-only. The released Run 88 entrypoint produced identical first actions, stage and target XY to grey-kit on all 24 observations. [Champion estimates, action hashes and reprojection errors](evidence/champion.json) · [Run 88 comparison](evidence/run88.json)

![Matched native and Isaac pickup RGB. Markers compare the projected target centre and first aim in wrist, left and right views.](evidence/comparison.jpg)

## Which views carried the decision?

| Current camera | Native target pixels across four parents | Result of restoring only this role under warm Isaac light |
|---|---:|---|
| Wrist | 563–1,209 | All 8 observations entered approach. Both warm/slate bolt aims still missed centre by 95–104 mm. |
| Left | 176–1,161 | All 8 remained in the missing stage. |
| Right | 519–1,463 | The four bolt estimates moved to 23–39 mm from centre. All 8 remained in the missing stage. |

Each intervention restores that role's current **and** goal image from the matching native pose. In cool/slate, restoring the right role recovered all four XY estimates. Every single-role intervention still left the arm holding. This distinguishes a visible object, a returned initial estimate and a controller willing to approach it. The warm condition implicates the wrist-dependent destination gate. The swaps do not distinguish current-wrist from goal-wrist effects.

The observed maximum cross-renderer target-mask centroid shift was 0.023 px. Mean absolute RGB change on intersecting target masks ranged from 13.2 to 68.5 levels per channel on the 0–255 scale. The projected-error fields in the report use native camera extrinsics and intrinsics independently of the detector. The Isaac scene omits the participant room textures and uses simplified materials and lights. Only the two Isaac light and table factors can be varied independently within this panel.

## Frozen ACT encoder

The bolt-only ACT step-10,000 export processed both bolt parents. Corresponding native/Isaac spatial feature maps (512 channels × 4 × 6) had cosine similarities of **0.407–0.550 wrist, 0.236–0.396 left and 0.328–0.512 right** across eight matched comparisons. The first-row maximum joint-command difference was **0.0290–0.0560 rad**. On the native target-only brass control the corresponding changes were 0.0008 and 0.0036 rad. The ACT head emits joint increments and gripper opening. Its spatial similarity and action changes measure sensitivity, with no learned XY readout or measured grasp outcome. [Model identity and versions](evidence/artifact.json) · [Per-view ACT results](evidence/champion.json)

## Geometry, physics and provenance

The current participant portal pack at `60b22ac` supplied the public `bolt_to_tray` reset, goal pose, UR12e, Robotiq 2F-140, fixture and actual fastener meshes. Both engines used the same compiled mesh vertices and full body/camera transforms. The engine independently reproduced the four original wire packets and all eight state hashes. Exported body, TCP and camera transforms agreed within 2 × 10⁻¹⁵ in metre position norm or absolute rotation-matrix entries. The scorer could use private truth, masks and matched cameras. Inference received only public packets. [Native mesh paths, digest, resolved USD prims and DOFs](evidence/physics.json) · [Scene and camera manifest](evidence/source-manifest.json)

* MuJoCo **4.0.1** had 44 velocity DOFs and 49 position coordinates per variant. Six arm hinges and eight gripper hinges plus five free bodies account for the 44 DOFs. Six arm actuators and one gripper actuator drive the robot.
* NVIDIA **Isaac Sim 6.2.0**, Vulkan RTX RaytracedLighting on an L40S, rendered each pose at zero physical time. The USD contained 327 collision prims for the bolt variant and 341 for the washer variant, zero articulated joints, zero rigid bodies and zero articulation roots. The experiment therefore measured no matched grasps. It introduced no training parents and executed no physical-arm, sealed or official episodes.
* The target files are `engine/rc_engine/assets/fasteners/bolt_m30x100.obj` and `washer_m33.obj`. They are the pack's converted Project Sim SimReady Hardware assets at revision `827f45cdffe63ae699351fdba58c50de73e4d40a`, CC BY 4.0. The independent native brass control uses the C36000 visual settings published in that pack's fastener manifest. Isaac varied the table material while retaining the target's extracted display colour. [SimReady Hardware source](https://huggingface.co/datasets/projectsim/simready-hardware/tree/827f45cdffe63ae699351fdba58c50de73e4d40a)

## Handoff

**DEX-17 · CORE evaluation · DONE.** Input `75ad4f5`. Owned scope is this directory. One L40S executed all four captures and saved 96 RGB frames and 96 masks. The cached image resolved in 0.24 s. The sandbox became ready in 656.8 s, then occupied its GPU for 143.35 s. Kit startup took 40.8 s and peak sampled device memory during captures was 4,692 MiB. Allocated-resource compute is approximately $0.14 using $1.95/GPU-hour, six cores at $0.1419/core-hour and 32 GiB at $0.024/GiB-hour. The estimate excludes storage and transfer. The launcher collected the archive after exit 0 and terminated the sandbox. [Actual Kit stdout](evidence/kit-output.txt) · [GPU and image receipt](evidence/modal-run.json) · [Scheduler timestamps](evidence/schedule.json)

**Decision.** Keep the candidate unchanged. Direct the next perception experiment at right-view target acquisition and wrist-based tray registration under cool/slate and warm lighting respectively. These four static parents provide no estimate of closed-loop success or physical-arm performance.

The complete native RGB, all USD poses, native reference masks, Isaac arrays and actual run logs are stored on Modal. A download verified SHA-256 `f638cfaee42cf2cce98e01df9c55666caa8880fa596ab5c20c6b752497d180d6`. CPU replay from the downloaded archive reproduced the entire champion and ACT results file byte for byte. The evidence verifier passed and the local scaffold suite ran 291 tests with 28 skipped. [Reproduction commands](REPRODUCE.md) · [Archive location and checksums](evidence/artifact.json)
