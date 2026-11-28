# Transfer to two Project Sim fasteners

The frozen v3 camera controller placed an unseen aluminium bolt on both test poses. It also placed an unseen brass washer on both poses **when the same washer was rendered grey**. Rendering either washer brass caused the controller to miss it before pad contact on all four runs. The real metal appearance and dynamics together gave zero washer placements on these two poses.

![Upstream meshes, wrist and side camera observations, and both goal choices in the mixed-object scene](evidence/transfer.jpg)

## Appearance control

On each row, both renderings used identical starting native physics hashes, mass, inertia, friction, pose, lighting, camera calibration and instruction per seed. The colour, specular response and shininess changed on both the current and goal views. The eight 1,200-step-capped episodes used seeds 93001 and 93003. All four original diagonal action hashes and terminal scores reproduced. The stock scorer requires tray placement, release, rest and a sustained hold. [Per-step motion summaries, action hashes and exact scores](evidence/washer_ablation.json)

| Washer geometry and dynamics | Rendering | Pad contact | Largest lift while in pad contact | Completed | Native scores, seed order |
|---|---|---:|---:|---:|---:|
| Pack M33, 6.52 g printed PLA | Grey | 2/2 | 191–192 mm | 0/2 | 3.9745, 3.8510 |
| Same M33 | Brass | 0/2 | 0 mm | 0/2 | 0, 0 |
| Upstream M30, 58.06 g brass | Grey | 2/2 | 188–189 mm | 2/2 | 94.8564, 94.8564 |
| Same M30 | Brass | 0/2 | 0 mm | 0/2 | 0, 0 |

The grey stock washers travelled 479–505 mm laterally and finished 25.37 and 36.65 mm outside the scorer's target. All brass-rendered runs entered the controller's `missing` stage and ended without pad contact. The largest lateral displacement among those four runs was below one micrometre. These observations distinguish a pre-grasp appearance sensitivity from the later placement error on the stock grey washer. Paired renderings with unchanged physics are a defensible collection target for this controller. Two positions and one lighting distribution cannot establish a general effect size.

## Matched bolt tests and a new mixed scene

On seeds 93000 and 93002 the pack M30×100 grey PLA bolt reached the tray in 194 and 193 steps. The Project Sim M27×80 aluminium bolt reached it in 188 and 187 steps, scoring 101.7423 and 101.8192. The cloned one-part tray scenario uses the package's actual UR12e, Robotiq gripper, three-view observations, generated goal imagery and native scorer. The registered competition tasks are unchanged. [All eight initial paired runs](evidence/results.json)

In a separate two-part scene at seed 93100, the M27 bolt and M30 washer appeared together. One instruction asked for the bolt and the other asked for the washer, with the unrequested object forbidden in the tray. The initial native state, full public proprioception and three current JPEGs were byte-identical. All three goal JPEGs and the instruction changed. Both attempts scored zero. Post-hoc one-object controls removed the other piece while retaining the target's measured start pose. Both still scored zero, so these runs cannot attribute the failures to the distractor. [Mixed reset and scores](evidence/mixed.json) · [Single-object diagnostic at those poses](evidence/solo.json)

These measurements describe a frozen, scripted camera controller. FLUX did not run. “Held out” refers to geometry absent from the organiser's participant fastener manifest and from this controller's evaluation panel. The probe establishes no claim about foundation-model pretraining or official competition standing. None of these seeds entered the final evaluation bank or training data.

## Asset provenance and physical assumptions

“SimReady Hardware” by Project Sim (Kaedim) is licensed CC BY 4.0. The two selected upstream IDs are `bolt_iso4017_m27x3_l80_aluminum` and `washer_iso7089_m30_brass`. Only the 76.8 KB catalogue and four source files for each of these two packages were fetched, requiring approximately 1.6 MB total. [Pinned upstream dataset](https://huggingface.co/datasets/projectsim/simready-hardware/tree/827f45cdffe63ae699351fdba58c50de73e4d40a) · [Licence](https://creativecommons.org/licenses/by/4.0/) · [Source hashes, dimensions, materials and sidecars](evidence/assets.json)

The USD Z-up stage declares one metre per unit. The converter flattens the visual geometry's transforms, triangulates faces, centres the mesh and rotates the bolt's long axis into the native body frame. The bolt spans 97.000 mm including its head, and the washer measures 56.000 mm outside and 4.000 mm thick. The converted meshes contain 21,022 and 1,008 triangles respectively. Their downloaded geometry payloads independently matched the Hub tree's LFS or Git object identity. All mass, centre of mass and inertia tensors derive from the upstream physical sidecars. Native sliding-friction coefficients are 0.35 for aluminium and 0.40 for brass. Contact geometry uses the benchmark's shape-specific hex head/shank and segmented ring proxies at the new dimensions. Rendering uses the organiser's material palette and native lighting. Restitution, friction pairs, printed surface finish and thread engagement have no real-world calibration here.

## Reproduce

Use the official practice engine with MuJoCo 4.0.1, NumPy 2.4.6 and OpenCV 4.13. Conversion also needs OpenUSD (`usd-core`), with no GPU or vendor account. Keep the pack and frozen policy directories read-only. The fixture source and calibration fingerprints are embedded in the results. The local capture used the 17 files from the fresh v3 frozen package, stored in `.local/encord-review/v1/frozen/fresh`. Set `POLICY` to that directory, `WEIGHTS` to its calibration and `NEW` to a fresh output root.

```sh
python -m data_pipeline.projectsim_transfer.assets "$NEW/sources"
python -m data_pipeline.projectsim_transfer.probe --sources "$NEW/sources" --policy "$POLICY" \
  --weights "$WEIGHTS" --out "$NEW/runs"
python -m data_pipeline.projectsim_transfer.mixed --sources "$NEW/sources" --policy "$POLICY" \
  --weights "$WEIGHTS" --calibration-runs "$NEW/runs" --out "$NEW/mixed"
python -m data_pipeline.projectsim_transfer.mixed --sources "$NEW/sources" --policy "$POLICY" \
  --weights "$WEIGHTS" --calibration-runs "$NEW/runs" --out "$NEW/solo" --solo
python -m data_pipeline.projectsim_transfer.washer_ablation --sources "$NEW/sources" --policy "$POLICY" \
  --weights "$WEIGHTS" --paired "$NEW/runs" --out "$NEW/washer-factorial"
python -m data_pipeline.projectsim_transfer.figure --sources "$NEW/sources" --mixed "$NEW/mixed" --output "$NEW/transfer.jpg"
python -m unittest discover -s tests -p test_projectsim_transfer.py -v
```

The local source cache, native camera captures and per-run records are under `.local/projectsim-transfer/v1/`. The JPEGs referenced in the JSONs live in their respective ignored capture directories.
