# 23:10 London data decision

**Admit 172 flat-M24 windows and 207 M36 windows for the next training run.** These are new, native MuJoCo applied-action labels. Start with the flat-M24 subset, since the frozen participant completed 0/9 M24 and 6/9 M36 held-out layouts. Keep the held-out bank frozen. The teacher used a separate train-only bank, with zero seed or reset-hash overlap against the archived evaluation banks. [Stock training admission](nut_decision_stock-v1.json) · [Native evaluation](run-evidence.json)

The teacher completed six of eight flat-M24 episodes and seven of eight M36 episodes with stock nut pairs and mixed distractors. The admission check replayed 6,757 steps. Every admitted lift and transfer sample had bilateral pad contact. Every transfer stayed at least 35 mm above the target’s start height. All sixteen attempts had zero protective stops and zero command clamps. One M24 attempt stopped at goal-pocket confirmation and another made no requested-part contact. The one M36 failure also made no requested-part contact.

On those same eight M24 resets, both frozen release policies made zero bilateral pinches and completed zero placements. One request failed the pocket check, three could not resolve a source, and four selected a source without obtaining a bilateral pinch. Each release placed five M36 nuts on the matching comparison resets. This gives six successful M24 demonstrations on layouts where the existing release missed the grasp.

- **Flat M24 admitted** `11963824`, `11963826`, `11963827`, `11963829`, `11963830`, `11963831`.
- **M36 admitted** `11963824`, `11963825`, `11963826`, `11963828`, `11963829`, `11963830`, `11963831`.

The stock windows and exact admitted rows are in the private Modal volume `reality-check-flux3-pilot`, at `/isaac-fasteners/20261128T2227/training/flat-nut-stock-v1.tar.gz`. The archive SHA-256 is `4a8eedfe88ee37da89dc17257412707f0569a9d5c55e4d0a533c0ade26097c07`. The included `manifest.json` is SHA-256 `6583fc099366349be4df3e6fa36414e7a5786432a26d7fad37c521c0587ba0ba`. All 379 window payloads match that manifest.

In the same training folder, `asset-provenance-v1.json` identifies the supplied 3D-printed kit geometry and the local catalogue derivatives by object ID. It gives separate identifiers to the synthetic render styles. The scored native runs use the organiser’s materials, physics and scorer. [Training geometry metadata](asset-provenance-v1.json)

## Geometry and simulator gates

Both Project Sim M24 derivatives passed four passive mixed-scene pocket drops each. Stock M24 also passed four. Stock M36 passed three and settled outside the native seating tolerance after the 15° release. These checks validate pocket fit for the tested releases. The native teacher’s actual reach, grip and scored hold determine action-label admission. [Pocket fit measurements](seat-fit-v1.json)

An independent train-only morphology bank admitted 60 deep-chamfer M24 windows from `11963901` and `11963905`, plus 116 M36 windows from four scenes with a derivative distractor. The shallow derivative contributed zero windows as the requested M24 target and appeared as a distractor in two admitted M36 episodes. Use `flat-nut-chamfers-v1.tar.gz` in the same private training folder as a separately tracked morphology ablation. Its manifest SHA-256 is `a3ec676e18596449df4bea59ab618a8acd9240fe51c67bd185839fba15df1106`. Its archive SHA-256 is `2ca9ddfd85bd458874d76e366850bf6b7b860d0c00d5a6500c3c5f424a713300`. [Morphology training admission](nut_decision_chamfers-v1.json)

On a same-layout native crossover, the teacher seated stock M24 on 6/8 starts, the deep derivative on 4/8 and the shallow derivative on 1/8. The shallow geometry passed the passive fit check. Its dominant scored failure was goal-pocket confirmation, which stopped six of its eight crossover attempts. The crossover contributes zero training windows. [Matched policy and morphology trials](nut_decision_comparison-v1.json)

Use the Isaac RGB and mask bank for perception. The frozen participant frequently failed to register the fixture in Isaac RGB even though the geometric masks aligned with native MuJoCo. The PhysX replay matched lift and retention but produced approximately 520 N peak pad normal force versus approximately 45 N native total pad force. These renderer and contact checks contribute zero action windows. [Perception handoff](README.md) · [Contact qualification](contact.md)
