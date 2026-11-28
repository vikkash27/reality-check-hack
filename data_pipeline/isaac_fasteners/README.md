# Isaac fastener perception and contact qualification

Isaac Sim 6.2 rendered and verified **104 independent current-pack layouts**, with 86 training and 18 validation parents. Two appearances yielded 208 observations and **1,248 RGB/mask pairs** across the current and goal views. The lowest Isaac–MuJoCo foreground IoU for regions of at least 25 pixels was **0.9844**. Every appearance pair had identical semantic masks and changed RGB by at least 16 levels on average per camera. The detector input contains synchronized views, settled object poses and camera poses for both phases. [Per-shard archive hashes, Modal runs and scores](run-evidence.json)

## Data and native scores

Use the private Modal volume `reality-check-flux3-pilot` and the immutable prefix `/isaac-fasteners/20261128T2227/perception/`. The five Isaac archives are `pilot.tar.gz` and `coverage-a.tar.gz` through `coverage-d.tar.gz`. Each includes `train.json`, `val.json`, `native.json`, the colour and mask payloads, and `validation.json`. The split belongs to the independent parent layout. Both appearances and all views of each parent inherit it. No official or sealed evaluation seeds are present. The masks use separate IDs for M24, M36 and the decoy, plus arm, gripper, fixture and table. Per-view labels include visible pixel counts and exclusive XYXY boxes. The existing `training.nut_perception.scenes.observation` loader reads the hashed JPEGs for both renderers.

`native-references.tar.gz` contains the entire 104-parent MuJoCo bank, with 86 training and 18 validation layouts and 624 current or goal RGB/mask pairs. The target has zero visible pixels in 12 wrist views and one left view. All 104 native reset hashes are unique. Use the Isaac shard archives for cross-renderer pairs.

The two synthetic appearance variants change the target shader, table shader and lighting together. They hold geometry, camera calibration and physics fixed. They are visual robustness hypotheses for a 3D-printed kit with unspecified print material and surface finish. The M24 and M36 use the current organiser geometry. The seeded decoy cycles through M16 washer, M12 nut and M30 nut. Native segmentation measures target visibility in all views. Goal images use the organiser’s goal arm pose and the same layout. These data supervise perception and carry zero expert action labels. [Asset provenance and archive key mapping](asset-provenance-v1.json)

On 18 matched, held-out authored MuJoCo layouts, both the candidate `c11228a` and the parent `7dc723c` completed six cases, all M36, and averaged 29.288 points. Every matched pair had byte-identical applied commands. There were zero stops or clamps. Each episode used the published native scorer, current pack and exact `ab823f4` camera calibration. At step zero, the candidate grounded a placement in 12 of 18 native inputs and zero of 36 Isaac inputs. Fixture registration was the first failure on 30 Isaac inputs. This measures an RGB transfer gap on geometrically matched images.

Five successful jobs used NVIDIA L40S GPUs with driver 620.70.06. Warm capture plus synchronous RGB/mask readback ran at 37.09–39.25 camera pairs/s. Peak sampled VRAM was 10,821 MiB. The four 24-parent workers took 207.7–212.3 seconds internally, including Kit startup, setup and encoding. The job record separates provider queueing and the failed RTX attempts. The private native and Isaac archives use the same parent IDs for the camera comparisons. [Run evidence](run-evidence.json)

## Close, lift and hold

The native current-pack script at seed `8625200` replayed 970 intervals of 5 ms using the UR12e and 2F-140 colliders. The Isaac Sim PhysX test prescribed the native link poses while simulating the bolt as a free rigid body. The native and PhysX final lifts were 141.527 mm and 141.215 mm. Both maintained bilateral pad contact on 400 of 400 hold samples. Relative hold slip was 0.094 mm in MuJoCo and 0.677 mm in PhysX. Final bolt positions were 0.906 mm apart. Native total pad-force peaks were 44.97 and 44.53 N. PhysX normal-only peaks were 519.46 and 526.55 N. The force discrepancy fails contact parity even before checking joint drives and gripper coupling. No action labels passed qualification. The sampled replay is in the private volume at `/isaac-fasteners/20261128T2227/contact/contact-replay.tar.gz` with SHA-256 `4cd9a8b051131edeb01aff8e5b6c5c2c9cda9e7f0279eb4ca2e88d6d403e7548`. [Contact evidence](contact-v1.json) · [Contact and Lab reproduction](contact.md)

Isaac Lab 3.0 also completed the 970-step replay in its own `SimulationContext`, using CPU PhysX in an L40S sandbox. The bolt retained 141.342 mm of lift, with 0.079 mm relative slip during the two-second hold and 0.938 mm final position error versus native. Its pad-force view returned zeros throughout. This run establishes retention and pose agreement for a prescribed-link replay. It contributes zero action labels. Its sampled trace is stored at `/isaac-fasteners/20261128T2227/contact/lab-contact-replay.tar.gz` with SHA-256 `0eff6fdf9f4ac3361ff5e89d1f7a387c11323e33d1a31be9e020c6f27a7cffac`. [Lab comparison](contact-lab-comparison-v1.json) · [Lab app](https://modal.com/apps/vikkash27/main/ap-vQbeDpMjCifSJ0WbYAE4LU)

A separate actual 14-DOF articulated Lab experiment stepped three independently authored environments for 1,080 steps each. The supplied drive commands moved the measured joints. The imported pads were already displaced at reset, invalidating its grip comparison. The same native diagnostic lifted both derivative nuts and the derivative washer, retained each for 1.25 s and released them with zero stops. A corrected exporter passed the local joint-frame check. Modal allocated neither corrected request after bounded waits on L40S and L4. The actuator workstream contributes zero action labels. [Articulated grasp experiment](vector_lab.md) · [Provider receipts](vector_lab_provider-v1.json)

## Native action-data admission

The separate flat-nut training bank contributes 555 native MuJoCo action windows from 13 independent train-only parents. It includes 172 stock flat-M24 windows and 60 deep-chamfer Project Sim M24 windows. The frozen release missed every M24 grasp on the eight matched stock training resets. The teacher completed six there. The published bundles retain the exact admitted cases, source pins, applied-action hashes and contact gates. [23:10 decision and artifact paths](DECISION_2310.md)

The new morphology cases use local derivatives of the pinned public Project Sim catalogue and the verified collision meshes. Join `asset-provenance-v1.json` on the target’s manifest `object_id` and use the frozen scene specs for distractor geometry. The shell, active Modal workspace, designated project environment files and named Keychain checks had no Project Sim credential at 23:02 London. The workstream used zero vendor generation credits. The prepared washer request specifies dimensions and geometry. [Training metadata](asset-provenance-v1.json) · [Shape-only request](projectsim-washer-shape-v2.json)

## Reproduce

Use current participant pack `60b22acaa2deda6b93b18d8af04e178f62a7c561`, Python 3.12 with MuJoCo 4.0.1 and OpenUSD 25.11, and Modal 1.5.5. Set `PACK`, `PY`, `MODAL_PY`, `RUN`, `WEIGHTS` and both policy directories to absolute local paths. Use fresh output directories. `SHARD` may be `pilot` or `coverage-a` through `coverage-d`.

```sh
export PYTHONDONTWRITEBYTECODE=1 RC_RENDER_OFFSAMPLES=0
export VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export PYTHONPATH=".:$PACK/starter/rc_sdk"
MOD=data_pipeline.isaac_fasteners
"$PY" -m "$MOD.prepare" "$RUN/$SHARD-pack" --shard "$SHARD" --engine "$PACK/engine"
"$MODAL_PY" -m "$MOD.launch" --pack "$RUN/$SHARD-pack" --out "$RUN/render-$SHARD-v1" \
  --accept-nvidia-license
"$PY" -m "$MOD.verify" "$RUN/$SHARD-pack" "$RUN/render-$SHARD-v1/samples.zip" "$RUN/verified-$SHARD-v1"
"$PY" -m "$MOD.evaluate" --arm candidate --source "$CANDIDATE" \
  --weights "$WEIGHTS" --engine "$PACK/engine" --pack "$RUN/$SHARD-pack" \
  --verified "$RUN/verified-$SHARD-v1" --out "$RUN/candidate-$SHARD.json"
"$PY" -m "$MOD.evaluate" --arm baseline --source "$BASELINE" \
  --weights "$WEIGHTS" --engine "$PACK/engine" --pack "$RUN/$SHARD-pack" \
  --out "$RUN/baseline-$SHARD.json"
```

Download an archive from the team workspace with `modal volume get reality-check-flux3-pilot /isaac-fasteners/20261128T2227/perception/pilot.tar.gz .` and check its SHA-256 against the run record.

## Handoff

- **Ownership and input.** Core simulation/data lane, DEX-14 follow-up, delegated by Vikkash. Input `main` `f9b931eecc4407231d894b8780c8025e2bca1522`. Owned scope `data_pipeline/isaac_fasteners/`. The frozen policies, detector, physical engine and official release are separate workstreams.
- **Compute preference.** For this hackathon, Vikkash wants the team’s existing Modal credits used actively for bounded parallel Isaac Sim and Isaac Lab experiments. Do not incur paid overage or external fees. The workspace opened at $15.42 metered and $0 billed, with a team-reported $2,500 grant. This lane uses at most two concurrent rendering sandboxes and one contact sandbox. Render sandboxes have a 420 s runtime cap. Contact jobs have a 600 s cap. Every attempt has its own app, sandbox and output path.
- **Actual billing.** The 22:58 London app-level report attributed $0.796 to rendering and $0.137 to contact and Lab qualification. Workspace billed cost was $0. App billing includes the completed capture jobs and attempted launches. The per-sandbox telemetry and provider billing snapshots are both recorded because some completed sandboxes returned partial live resource counters. [Billing and run IDs](run-evidence.json)
- **Acceptance.** Native scores require paired reset-state, initial image and instruction hashes. Renderer release requires shape, checksum, foreground overlap and appearance-invariance checks. `make check` on the current pack ran 283 tests with 17 skips. The held-out layouts and PhysX replay contribute zero action-training demonstrations.
