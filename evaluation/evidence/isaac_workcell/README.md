# Isaac Sim public workcell pilot

**The supplied UR12e, 2F-140, fixture and fasteners rendered together in Isaac Sim 6.2 on one Modal L40S.** Replicator produced paired 640 × 360 RGB and semantic images from the tool-mounted wrist camera and the two calibrated tripod cameras. At reset, the smallest visible fixture, bolt or nut mask overlap across four public seeds and three views was **0.9989 IoU** against the native MuJoCo renderer. Four cells delivered **35.4 camera pairs/s** in aggregate. This is a kinematic data-generation test.

## What was imported

The CPU converter loads the actual compiled MJCF for the public practice task `bolt_and_nut_to_fixture`. The public bundle was published from `f864e36a1fd1d948222db176a43043a7e3b8db03`. The USD prototype stores the compiled mesh vertices, triangle indices, geom offsets and body hierarchy in metres, Z up. The engine has already applied each source mesh scale and MuJoCo’s mesh-frame reorientation. Reset layers reuse this prototype and carry the actual seed-specific object, arm, wrist and tripod poses. [CPU pack, runtime fingerprints and FK residuals](source.json)

| Component | Visual and collision geometry in the USD |
|---|---|
| UR12e and wrist mount | The pack’s flattened UR12e URDF/MJCF uses UR10e visual meshes selected by the upstream UR12e description. The USD includes 22 visual geoms across the arm, bracket and camera housing. The 12 contact-enabled geoms retain the pack’s arm and wrist collision geometry. |
| Robotiq 2F-140 | Twelve visual geoms across mount, palm, links and pads, plus 12 contact-enabled geoms. Each hinge keeps its parent frame, local axis, reset angle and pivot when composing the USD pose. |
| Fixture | The two supplied visual meshes include the body and lettering. The 294 separate colliders preserve the tray, bores and hex pockets. Measured visual bounds are 250.000 × 230.000 × 115.000 mm. |
| Parts | M16×50 target bolt, M24×70 decoy bolt, M30 nut, and active washer clutter. The full visual bolt lengths including their heads measure 60.000 and 85.000 mm. The nut measures 46.000 mm across flats and 25.600 mm thick. Each bolt has a convex hex head and cylindrical shank for collision. The nut uses the supplied convex collision mesh. |

The collision export includes geoms with nonzero MuJoCo contact type or affinity, preserves those two source values as metadata, and marks collision-only shapes invisible. During capture, a kinematic shoulder-pan sweep moves the arm and wrist camera by 3°. Physics contact response, gripper coupling, masses, servo dynamics and collision filtering equivalence remain unvalidated. The pilot excludes the room, textures, detailed material shading and camera noise. Simple lighting makes the table bright and some small grey parts low contrast. [Scale audit and pixel validation](validation.json)

## Cross-renderer validation

The four even development seeds were 10002, 10004, 10006 and 10008. For each, the CPU test compared USD transform composition with MuJoCo forward kinematics for 30 body frames (including world), the gripper TCP and all three cameras. The largest position discrepancy was 2.52 × 10⁻¹⁶ m. The largest absolute rotation-matrix element discrepancy was 1.89 × 10⁻¹⁵. Both implementations use the same supplied model dimensions. These residuals check the conversion and say nothing about physical-arm calibration.

Pixel checks compare an Isaac Replicator semantic buffer against MuJoCo geom-ID segmentation mapped to the same class names. Each pair uses the same seed, pose and camera role. IoU below pools intersections and unions over four reset scenes before division.

| Camera | Fixture | Small bolt | Large bolt | Nut |
|---|---:|---:|---:|---:|
| Wrist | 0.99993 | 1.00000 | 1.00000 | No visible pixels |
| Left | 0.99997 | 1.00000 | 1.00000 | 1.00000 |
| Right | 0.99998 | 1.00000 | 0.99972 | 1.00000 |

The small bolt was also occluded in the left view for seed 10008 in both renderers. The CPU verifier separately applied the 3° shoulder offset to MuJoCo and compared all 12 end views. The lowest visible-class IoU at the end was 0.9989. Role-specific RGB and class files round-tripped through the archive. RGB hashes, mask histograms and geometrical overlaps were checked after download. Only the two endpoints were persisted. Labels and engine state live in the offline generation/evaluation tools. The contestant policy consumes none of these private fields. [Per-seed and per-camera checks](validation.json)

## One L40S measurement

Each cell used the canonical three cameras. Both configurations shared one Kit process. Each measurement includes 24 pose updates, synchronous Replicator steps and CPU array access after six warmup steps. PNG encoding, initial scene setup and archive transfers were outside the timed intervals.

| Cells | Cameras | RGB + mask pairs | Timed seconds | Pairs/s, aggregate | Three-view steps/s per cell | Sampled board VRAM |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 3 | 72 | 2.780 | 25.90 | 8.63 | 2,586 MiB |
| 4 | 12 | 288 | 8.136 | 35.40 | 2.95 | 3,655 MiB |

Four cells delivered 1.37× aggregate throughput. The GPU was an NVIDIA L40S with driver 620.70.06 and 46,068 MiB total VRAM. Sampled memory use before startup was 7 MiB. Kit startup took 40.77 s. CPU image preparation hit the successful probe’s cached image in 0.23 s. The launcher terminated the single sandbox after 140.15 s from creation request to cleanup (2.34 min). The worker exited 0 and a follow-up sandbox poll confirmed termination. Optional NVIDIA data collection was omitted and Kit telemetry was disabled in the launch options. [Raw timings, runtime digest, samples and IDs](run.json)

Estimated sandbox compute was **$0.139** using 140.15 s at $1.95/L40S-hour, $0.1419/core-hour for six cores and $0.024/GiB-hour for 32 GiB. Rates came from the workspace’s `modal billing rates --json`; this estimate excludes CPU preparation, transfers and taxes. The sandbox hard limit was 420 s, below the allocated 12 GPU-minutes. The experiment used one allocation.

## Reproduce

From the repository root, use the supplied engine environment, an authenticated Modal 1.5.5 client, fresh output directories, and the accepted NVIDIA container licence. The CPU example installs only the USD wheel into an ignored directory.

```sh
ART=.local/isaac-workcell
ENGINE_PY="$HOME/Downloads/reality-check-practice/engine/.venv/bin/python"
mkdir -p "$ART"
uv pip install --python "$ENGINE_PY" --target "$ART/usd" 'usd-core==25.11'
PYTHONPATH="$ART/usd" "$ENGINE_PY" -m infra.modal.isaac_workcell_prepare --out "$ART/pack-new"
# Use the Python interpreter with the authenticated Modal client for this call.
python -m infra.modal.isaac_workcell --pack "$ART/pack-new" --out "$ART/run-new" --accept-nvidia-license
PYTHONPATH="$ART/usd" "$ENGINE_PY" -m infra.modal.isaac_workcell_check --pack "$ART/pack-new" --run "$ART/run-new"
```

On the measured worktree, `.local/isaac-workcell/run1/samples.zip` holds 30 RGB/class pairs, including the repeated first seed, and `sample_views.png` shows its reset wrist, left and right views. All image samples and generated USD assets are ignored by Git. Each class PNG stores one byte per pixel. The `classes` list in the source manifest gives the label at each integer index. The public package supplies the upstream asset notices for [Universal Robots](https://github.com/UniversalRobots/Universal_Robots_ROS2_Description/tree/0eb1a861f7772fceb38510d90fa2f98ec668070c), [Robotiq](https://github.com/robotiq/robotiq-ros/tree/31c57bbb052063d6b6c3e9602dbc534db1e9831b), [geodude_assets](https://github.com/personalrobotics/geodude_assets/tree/f130a8f435ef7780fbc28014805c25cce6acd67b) and Project Sim’s fasteners under CC BY 4.0. [SimReady Hardware](https://huggingface.co/datasets/projectsim/simready-hardware) · [NVIDIA Replicator annotator examples](https://docs.isaacsim.omniverse.nvidia.com/6.2.0/replicator_tutorials/tutorial_replicator_isaac_snippets.html)

## Handoff

**DEX Isaac workcell · CORE · DONE.** Vikkash owns runtime integration. Codex implemented the new `infra/modal/isaac_workcell*.py` tools and this evidence directory from input `476a232`. The public task and seed list above describe the entire pilot. There were no model revisions, task scores, action latencies or official submissions. Existing project dependency manifests were untouched. The use supported by this result is labelled multiview rendering at known poses. Joint control, grasp/insertion rollouts, dynamics transfer, Isaac Lab training and policy promotion would each require independent evidence.
