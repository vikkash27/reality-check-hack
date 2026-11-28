# DEX-17 grey fastener transfer panel

Four **local derivatives** of Project Sim’s SimReady Hardware catalog exercise washer landing and M24 nut handling. The two washer variants share a topology and the two nut variants share a topology. Each pair changes several dimensions together. Use the pair to test robustness to the entire variant. The source meshes, measured bounds, face counts, modification parameters and SHA-256 identities are recorded in [the asset manifest](assets-v1.json) and [builder](assets.py).

| Geometry | Measured outside diameter or across flats | Bore¹ | Thickness | Rim or chamfer |
|---|---:|---:|---:|---:|
| Wide-rim washer | 60.00 mm | 31.00 mm | 2.50 mm | 14.50 mm radial rim |
| Narrow-rim washer | 58.00 mm | 36.00 mm | 3.40 mm | 11.00 mm radial rim |
| Shallow-chamfer M24 derivative | 35.00 mm | 20.17 mm | 20.00 mm | 0.70 mm axial chamfer depth |
| Deep-chamfer M24 derivative | 36.00 mm | 20.75 mm | 21.00 mm | 1.80 mm axial chamfer depth |

¹ Nut bore is twice the minimum vertex radius of the visual mesh. Chamfer depth is measured at the outer hex corners. These are digital measurements. The variants use the participant pack’s grey appearance, friction and effective printed density of 680 kg/m³. The engine integrates mass, centre of mass and inertia from each transformed, oriented triangle mesh. The washer uses the native ring of box colliders so the bore stays open. The nut’s native convex hull retains the exterior flats and chamfer and fills the bore for contact. These scenes support external grasp and pocket placement. They cannot evaluate threading.

**Attribution.** SimReady Hardware by Project Sim (Kaedim), CC BY 4.0, revision `827f45cdffe63ae699351fdba58c50de73e4d40a`. The builder verifies both pinned geometry payloads. We remapped the M30 washer’s inner/outer radii and height. We changed the M24 nut’s across-flats dimension, thickness and axial chamfer band, then rotated its flats into the organiser’s body frame. Both source materials were replaced with the local grey printed material. [Pinned catalog and licence declaration](https://huggingface.co/datasets/projectsim/simready-hardware/blob/827f45cdffe63ae699351fdba58c50de73e4d40a/README.md) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)

## Dataset handoff

The durable shared artifact directory is `.local/projectsim-curriculum/dex17-v1/` in the **integration checkout**. The assets subdirectory holds all four metre-scale OBJ files and their manifest. The panel subdirectory holds its own manifest and eight compressed journals. The Git evidence can be used independently of that machine to rebuild the batch using a fresh output directory.

- **Washer landing.** Both derivatives run on seeds 8172400 and 8172401. The goal is placement in the tray. A grey nut is forbidden there.
- **M24 on edge.** Both derivatives run on seeds 8172410 and 8172411. The goal is placement in the M24 pocket. A grey washer is forbidden there.
- **Partition.** Every capture has split `transfer_only_heldout`, is excluded from training, and contributes zero to the 1,000 stock demonstrations. A seed is shared within each geometry pair for controlled comparison. Parity swaps target and decoy spawn regions, and the room changes from workshop to office. The native public profile jitters fixture, cameras, light and part poses. The evaluator validates an edge-on reset for every nut.
- **Journal.** Each observation precedes the first applied row of its chunk. It contains current wrist, left and right 640 × 360 JPEGs, measured proprioception and an instruction. Step zero also carries all three goal views. Every subsequent step record contains the six requested increments plus absolute opening and the six measured changes to the commanded targets plus absolute opening. Only executed rows are journalled. The verifier reconstructs a fresh native reset, decodes all JPEGs and checks target changes, measured joints, final object poses, native success and terminal score.
- **Consumer.** `panel.task_for(tt, asset_record, asset_directory)` builds an isolated native task. The full geometry paths and part IDs are private to that instance. Teacher and collector code can load it without registering a task in the competition engine.

## Frozen camera policy

All eight episodes reached the 1,200-step cap without a protective stop. Every decoy stayed clear of its forbidden destination. The policy's source digest is `89af0a07` and its calibration digest is `85e21066`. Scores below come from the unchanged native scorer on the transfer tasks. [Eight episode records and journal hashes](panel-v1.json)

| Target and goal | Native scores on the two layouts | Bilateral pinch | Completed |
|---|---:|---:|---:|
| Wide-rim washer → tray | 1.163, 0.000 | 2/2 | 0/2 |
| Narrow-rim washer → tray | 2.002, 3.951 | 2/2 | 0/2 |
| Shallow-chamfer nut → M24 pocket | 0.000, 0.000 | 0/2 | 0/2 |
| Deep-chamfer nut → M24 pocket | 0.000, 0.000 | 0/2 | 0/2 |

Both washer meshes had 16 ring collision segments and masses of 3.52 and 3.75 g. Every washer rose 180–190 mm during a bilateral pinch. The native terminal distance ranged from 36 to 302 mm, and one wide-rim washer ended in the M36 pocket. The nuts had masses of 9.39 and 10.33 g and one convex collision mesh each. Three nut episodes contacted the nut, and one held at reset after the controller could not resolve its size or position. No nut achieved bilateral contact. Retain these journals for failure review. They contain zero accepted demonstrations.

The in-process timings include camera journal writes. This run did not measure HTTP latency, startup, peak memory, real-arm performance or FLUX performance. The authoring and evaluation used local CPU resources with zero paid GPU or Project Sim usage.

## Contact diagnostics

Eight one-second passive simulations use a separate seed, 8172500. The arm remains at home. Dropping the washers from 30 mm above the lip with a 12° tilt produced **11.7–15.5 mm** lateral drift when the 30 mm reference radius overlapped the lip by 3 mm, and **3.6–3.8 mm** with 5 mm clearance. All four ended with the native tray pose predicate satisfied. An edge-on nut received a lateral force for 30 ms with a 12 mm lever arm. At 0.2 N the two nuts slid 12.3 and 14.9 mm and remained edge-on. At 0.8 N they moved 248 and 340 mm and neither finished flat. Their final speeds were still 8–9 mm/s. These externally initialised experiments carry no policy score or demonstration label. [Per-case physics measurements](contact-v1.json)

## Reproduction

Use the practice engine environment with MuJoCo 4.0.1, NumPy 2.4.6, OpenCV 4.13, Pillow and the local SDK. Mesh preparation also uses usd-core 25.11. For the staged run, ENGINE pointed to the shared pack’s engine, POLICY to a checkout of `7dc723c6ce81fac35d72a179f6be42bc5663d0c3`, and WEIGHTS to the shared five-file camera calibration. SOURCE_CACHE is the prior Project Sim transfer source cache. Missing source layers are fetched from their pinned public revision.

```sh
export PYTHONPATH=".:rc_sdk:${CV413}:$PYTHONPATH"
export VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
MOD=data_pipeline.projectsim_curriculum
"$PY" -m "$MOD.assets" "$NEW/assets" --cache "$SOURCE_CACHE"
"$PY" -m "$MOD.contact" --assets "$NEW/assets" --engine "$ENGINE" > "$NEW/contact.json"
"$PY" -m "$MOD.panel" --assets "$NEW/assets" --engine "$ENGINE" --policy "$POLICY" \
  --weights "$WEIGHTS" --out "$NEW/panel"
"$PY" -m "$MOD.verify" --assets "$NEW/assets" --engine "$ENGINE" --panel "$NEW/panel"
"$PY" -m unittest discover -s tests -p test_projectsim_curriculum.py
```

## Remote generation handoff

[Prepared one-asset request](remote_request.json) for the lead. The create endpoint is `POST /v1/assets/standard`. The JSON’s `body` is the HTTP body. Preserve the supplied idempotency key and exact body on retry and send the bearer credential only to the vendor. One rigid MuJoCo reconstruction reserves six credits and settles at four. Before executing, confirm six available gift credits on the billing dashboard and unset collision granularity in the account’s resolved settings. The API’s published settings endpoint reports generation defaults. Its OpenAPI schema exposes no balance operation. The worker had no token, an anonymous asset read returned HTTP 401, and no billed create was issued. [Standard asset API and pricing](https://docs.projectsim.ai/creating-assets/assets-standard) · [Live API schema](https://api.projectsim.ai/openapi.json)

Record any later remote asset and job ID, package checksums and allowed usage from that account separately. Standard generation takes target dimensions in the prompt. Measure mesh scale, thickness, opening and contact geometry on the returned package before admitting it to a new panel revision.
