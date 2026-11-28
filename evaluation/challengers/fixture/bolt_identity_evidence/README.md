# M16 regrasp identity on the public fixture

The identity challenger completed all 12 full fixture episodes in the native public simulator. On development seed 3 the frozen controller put the M24 decoy in the M16 bore. The challenger seated both requested parts and scored 73.37. All scores below use instruction order, both subskills and the official 1,200-step limit.

| Fixture panel | Frozen | Clearance only | Clearance + M16 verification |
|---|---:|---:|---:|
| Development 0–3 | 3/4 · 57.15 | 3/4 · 58.85 | 4/4 · 74.87 |
| Fresh comparison 64–71 | 7/8 · 68.48 | 8/8 · 76.43 | 8/8 · 76.43 |

Each cell shows completions and mean score. Nine cases produced byte-identical actions with all three variants. The other three were:

| Seed | Frozen score | Clearance only | Clearance + verification | Outcome |
|---:|---:|---:|---:|---|
| 1 | 75.38 | 74.69 | 72.87 | All completed. The challenger seated the M16 less precisely. |
| 3 | 0.00 | 7.50 | 73.37 | Only the full challenger seated both parts. Clearance alone preserved the seated nut. |
| 71 | 9.57 | 73.17 | 73.14 | Both clearance variants preserved the seated nut through the bolt placement. |

The official scorer imposed no decoy violations on either modified variant. On seed 1, the M16 finish quality fell from 0.958 to 0.592. On seed 71, the full identity check scored 0.03 below clearance alone while still completing the task.

## Why seed 3 changed

The leaning M16 needs to be set down and grasped again. In the frozen run the laydown left the M16 touching the larger bolt in the wrist view. The goal right camera shows the M24 remaining on the table, which allows the challenger to project its visible footprint onto the tabletop. When the intended landing centre falls within 58 mm of such a footprint, the challenger shifts its landing sideways. On seed 3 the projected clearance increased from 29.7 to 74.4 mm.

The controller then fits only separated, elongated wrist components consistent with the M16's length and width. The accepted seed 3 silhouette measured 65.8 × 24.1 mm on the estimation plane. A second wrist measurement during descent updated the head pose before the jaws closed. The camera's shape measurements include perspective and segmentation error. The inference path uses public images and proprioception.

[Frozen wrist at regrasp, step 336](seed3-frozen-regrasp.jpg) · [Challenger wrist at regrasp, step 336](seed3-identity-regrasp.jpg)

## Evidence and integration

The ablation keeps the same protected laydown and removes the wrist identity filter and descent refinement. All 36 episodes started from the same 12 paired state hashes. Every rerun of the frozen controller reproduced the archived action hash. The 0–3 panel includes the failure used to develop this change. The 64–71 panel was already available as a fixture comparison and was rerun after freezing this challenger. The final evaluation seeds were excluded.

The candidate is an opt-in module. The [integration patch](integration.patch) switches the fixture router import and adds the new module to the export whitelist. It applies cleanly to the frozen export and remains unapplied. The native runs used Apple Silicon, MuJoCo 4.0.1 and the public practice participant pack. Official competition-image and hidden-task outcomes remain unmeasured.

[Frozen native episodes](frozen.json) · [Clearance-only ablation](clearance-only.json) · [Identity challenger episodes](identity.json)

Run `python3 evaluation/challengers/fixture/bolt_identity_evidence/verify.py` to verify the saved comparison. To replay a panel, run the following in the practice engine environment with OpenCV, the team SDK and the pinned Kazy release cache. Change the variant to `frozen` or `clearance-only` for the controls.

```sh
python -m evaluation.challengers.fixture.bolt_identity_evidence.run \
  --variant identity --seeds 0 1 2 3 64 65 66 67 68 69 70 71 \
  --out /tmp/fixture-identity-repeat.json
```
