# Which washer did the original 99 demonstrations use?

**All 99 used the organiser’s full-scale DIN 125-A M33 washer, lying flat, with the public tray as its destination.** Every selected journal completed the native release and settling test. The old six-action training cache retained a post-close fully open command for **0/99**. The archive therefore supports keeping the stock asset and recovering the missing opening examples from the original actions. [Selected parents, provenance and outcomes](demo_provenance.json) · [Three stock-versus-collector reset pairs](matched_resets.json)

## Supplied geometry

The fastener manifest uses metres. Dimensions below are in millimetres, in the order **outside diameter / bore diameter / thickness**. The M designation is the nominal size. The OBJ measurement uses twice the maximum and minimum vertex radius about the body Z axis and the full Z span. The tessellated mesh has 504 vertices and 1,008 triangles per washer. [Mesh measurements, XYZ bounds and SHA-256 identities](native_probe.json)

| Supplied asset | Public role | Manifest (mm) | Measured OBJ (mm) |
| --- | --- | --- | --- |
| `washer_m33` | Odd-seed tray target | 60 / 34 / 5 | 60.001 / 33.999 / 5.000 |
| `washer_m12` | Fixture-task clutter | 24 / 13 / 2.5 | 24.001 / 12.999 / 2.500 |
| `washer_m16` | Fixture-task clutter | 30 / 17 / 3 | 30.001 / 16.999 / 3.000 |
| `washer_m20` | Fixture-task clutter | 37 / 21 / 3 | 37.001 / 20.999 / 3.000 |

The organiser converted the four visual meshes from Project Sim’s SimReady Hardware catalogue at `827f45c`. That provenance applies to the supplied kit itself. The stock M33 OBJ loads at [1, 1, 1] scale, with both collision flags zero. The sidecar lists a cylinder, which the organiser's washer-specific builder replaces with **16 overlapping boxes around the rim**. The live part has an open centre. Its mass is **6.52364 g**, from the organiser’s volume and 680 kg/m³ effective density. Each active geom uses the stock sliding, torsional and rolling friction parameters **[1.2, 0.04, 0.001]**. The simulator calls its supplied material `pla_grey`. Physical-kit mass, print polymer and friction were not measured in this audit. [Compiled geometry comparison](matched_resets.json) · [Individual contact boxes](native_probe.json)

## What the collector changed

The frozen index SHA-256 is `71cd7d2ebd87ca251868572531126a94360fcae76ddce4dae35bb20819a76077`. Its 300 training parents comprise 101 bolt, 99 washer and 100 fixture episodes. The 12 validation parents are separate. The original collection used pack `60b22ac`, the stock collector `03d8ec5`, teacher `7dc723c` and calibration `ab823f4`. All 300 files from that participant ZIP matched the extracted pack byte for byte. A second participant ZIP labelled `b19c5a6` differed in the publication marker alone. [Archive comparison](matched_resets.json) · [Per-parent seeds, room, reset, trajectory and cache identities](demo_provenance.json)

The wrapper instantiates the organiser’s MuJoCo `TabletopEnv("bolt_to_tray")`, selects a public odd seed and supplies the room. All 99 selected scenes used task object `washer`, asset key `washer_m33` and seat `tray`. The historical collector preserved the OBJ, scale, collision ring, inertia, mass, friction and scorer. Layout offsets moved the fixture, task objects and active clutter together in world X. **85** selected parents had zero offset, **8** had +3 mm and **6** had −3 mm. Seven selected seeds exercised outer spawn corners. The 99 starts covered four rooms, 99 distinct fixture poses and 99 distinct side-camera offset sets. They used zero, one or two active clutter nuts in 37, 30 and 32 scenes. [Collector environment and placement](../../public_curriculum/collect.py#L83) · [Archive distributions](demo_provenance.json)

We reran a direct public reset and the original collector path for seeds **23731001, 23731017 and 23731071** under MuJoCo 4.0.1. Each collector state hash exactly reproduced its archived hash. The settled washer moved **0.00000, +2.99991 and −3.00000 mm** in X relative to the corresponding public reset. All six compiled models had the same visual mesh, unit scale, visual collision flags, 16 contact boxes and their friction, mass, principal inertia and tray destination. All 99 recorded centres rested **2.4959 mm** above the table. Three extra public odd-seed resets contacted the table alone and settled flat. [Reset hashes and physical deltas](matched_resets.json) · [Support contacts and normals](native_probe.json)

## What the native task scored

The fixture tray has a **95 × 222 mm** interior, a floor at 4 mm and a wall top at 22 mm. For the M33, the public predicate checks the **washer centre** within the tray footprint and its underside below the wall top plus a 30 mm stacking allowance. It requires release from robot contact, translational speed at most 0.08 m/s, clearance of wrong seats and decoys, and six consecutive qualifying 20 Hz control steps with no protective stop. It has no washer-axis alignment requirement. All 99 selected episodes passed and replayed. They account for **29,314** native control steps, with a mean score of **95.23** and a range of **94.43–100.49**. The full washer training-attempt ledger contains **137 successes in 229 attempts**, 84 timeouts and eight force stops. The selected 99 are successful demonstrations. [Scores and selection ledger](demo_provenance.json)

**Fixture and bolt fit are separate capabilities.** Centred 16, 24, 30 and 33 mm pins passed through the copied stock collision ring in a gravity test. Centred 35 and 36 mm pins stopped, as did a 30 mm pin offset by 2.5 mm. In the full native engine the washer fell over actual standing M24 and M30 bolts and rested on their heads. The M16 shank clears the bore, while its head is too small to retain the washer. Native task validation rejected the M16 head-supported stack and washer-in-hex-pocket goals. Eight hand-initialised, gravity-settled cases reached the native hold, covering the tray, all three fixture mouths, both supported standing bolts and both matching through-fixture stacks. A washer over a fixture mouth lies on the top face. These tests supplied zero demonstrations. The 99 tray episodes exercised none of those assembly targets. [Pin results and native pose tests](native_probe.json) · [Probe implementation](native_probe.py)

## Why the training cache matters

The compact cache contains **3,555** washer windows of six applied actions each. None of the 99 parents retained a fully open target after the first retained closed command. The teacher's phase name cannot stand in for its applied gripper action. Of the successful journals, 88 ended in the teacher’s `missing` state, which commands an open gripper, and 11 ended in `open`. The original scorer confirmed release on all 99. The historical journal metadata does not establish continuous bilateral pad contact for the full set. [Per-parent phases and cache frames](demo_provenance.json)

The learning owner checked three original washer trajectories directly and found a terminal opening command in each. This audit independently checked two more raw trajectories against every one of their retained actions. On seed **23741007**, the teacher commanded fully open at frames **294–303** and the cache ended at **293**. On **23741005**, the teacher commanded fully open at **216** and the cache ended at **203**. The old reader required 16 remaining actions and the fitted head used only the first six. Recovering six-step windows with six actual future actions, or masking a shorter tail, addresses this specific loss of labels. Its effect on a learned policy still requires a scored rerun. [Archived raw and cached gripper values](demo_provenance.json) · [Reader eligibility rule](https://github.com/vikkash27/reality-check-hack/blob/e0256d5219d2450a9fa9500fe75215673409468c/data_pipeline/scale_public/load.py#L104) · [Six-action fitting cache](https://github.com/vikkash27/reality-check-hack/blob/55103336ad461640a027dad16aeb5c79fedc272e/training/scale_public_fit/data.py#L41)

## Other washers used by the team

| Asset or experiment | Outside / bore / thickness (mm) | Use |
| --- | --- | --- |
| Project Sim catalogue M30, ISO 7089 | 56 / 31 / 4 | Separate morphology and appearance transfer experiment |
| Local wide-rim derivative | 60 / 31 / 2.5 | Practice variant |
| Local narrow-rim derivative | 58 / 36 / 3.4 | Practice variant and Isaac Lab articulation diagnostic |
| Prepared Project Sim generation request | 60 / 34 / 2.5 | Unsent shape prompt |

None of these supplied an asset or action label to the original 99. Isaac rendering and Lab diagnostics used separate manifests. Material words in source catalogue identifiers identify digital packages. [Catalogue export](../../projectsim_transfer/evidence/assets.json#L100) · [Derivative definitions](../../projectsim_curriculum/assets-v1.json#L22) · [Isaac Lab provenance](../vector_lab.md) · [Unsent prompt](../projectsim-washer-shape-v2.json#L11)

## Source and reproduction

Paths below are relative to the participant ZIP's `engine/rc_engine/` directory unless otherwise indicated.

| Question | Source |
| --- | --- |
| Asset provenance, table and unit convention | `assets/fasteners/VENDORED.md:3`, `:32`, `:44`, `:62`; `assets/fasteners/manifest.json:476`, `:689`, `:740`, `:791` |
| Object, seed parity, spawn, clutter and goal | `assets/tasks/bolt_to_tray.json:6`, `:39`, `:42`, `:46`; `assets/tasks/bolt_and_nut_to_fixture.json:17` |
| Material, OBJ, inertial and ring construction | `tasks/tabletop.py:167`, `:281`, `:914`, `:921`, `:928`, `:936`, `:958` |
| Fixture dimensions and fit validation | `assets/fixture/fixture_v3.json:9`, `:35`; `tasks/tabletop.py:638`, `:712`, `:1515`, `:1572` |
| Public tray scoring and success hold | `tasks/fixture.py:144`; `tasks/tabletop.py:113`, `:1565`, `:1609`, `:1644`, `:2178`; `score.py:5` |
| Historical wrapper, teacher selection and step-by-step replay | `data_pipeline/scale_public/protocol.py:23`, `:54`; `episode.py:54` on the [collection branch](https://github.com/vikkash27/reality-check-hack/tree/e0256d5219d2450a9fa9500fe75215673409468c/data_pipeline/scale_public); stock `data_pipeline/public_curriculum/collect.py:83`, `:126`, `:220` at `03d8ec5` |

On the team Mac, set `PACK` to the extracted `60b22ac` pack, `COLLECTION` to the recovered `.local/scale-public/v1` directory, and `ZIP1` and `ZIP2` to the original and second participant ZIPs. Use a fresh output directory and the existing MuJoCo 4.0.1 Python environment.

```sh
export MUJOCO_GL=cgl RC_SAFETY_STOP=enforce
python -m data_pipeline.isaac_fasteners.washer_audit.native_probe --engine "$PACK/engine" --out "$OUT/native_probe.json"
python -m data_pipeline.isaac_fasteners.washer_audit.matched_resets --engine "$PACK/engine" --archive "$ZIP1" --second-archive "$ZIP2" --collection "$COLLECTION" --out "$OUT/matched_resets.json"
```

WAS-99 was a simulation/data audit based on `ad4bc7f`. All new probes ran locally. The experiment used zero Modal GPU time, generated zero training labels and made no submission. Its physical measurements describe the supplied simulation. Real printed tolerances and post-training policy performance remain unmeasured here.
