# Day 2 camera-guided policy plan

## Starting point

Vikkash owns integration and the official hourly slot. This is the core ML-03 / EVAL-01 milestone for 28–29 November 2026. The branch is `eval/day2-camera-binding`, based on live upstream `f9b931eecc4407231d894b8780c8025e2bca1522`. Work is scoped to this plan and `evaluation/challengers/day2_camera_binding/`. The deliverable is a reproducible paired terminal benchmark, an isolated participant overlay and an inspectable recording. Acceptance requires `make check`, an exact-export organiser self-test with the real calibration, and measured closed-loop results on a predeclared panel.

- The team's official scores went from 6.40 to 14.52. The latter scored 76.19 on tray and 39.99 on fixture, with all four undisclosed task scores at zero. The reported leader was at 89 at the Day 1 handoff. The four undisclosed tasks carry 75% of the total. Authored cases estimate specific skills only.
- Frozen ACT–FLUX with 101 single-bolt training episodes finished 0/12 matched terminal trials against 10/12 for geometry. Preserve that as evidence for prioritising the geometric executor. An older authored transfer diagnostic held on all 20 and completed 0/20. The camera-grounded fastener policy finished 7/8 fresh trials across two authored compositions. Separate M16 fixture diagnostics seated 40 tip-first starts and missed five head-down starts.
- The active incumbent for this experiment is the integrated grey-kit participant `7dc723c`. It has existing M16/M24 bolt, M30 nut and M33 washer perception, plus grey nut size selection, clipped fixture registration and transfer dispatch. The later M36 tray-vs-pocket challenger `785ce03` scored 6/12 vs 5/12 for this champion on its authored goal contrasts. Keep that result separate. The M16 held-tip and typed-language intervention branches also have prior attempts to review before further work.

## Work in order

1. Freeze the champion source, the five-file calibration snapshot `Kazybek/dexterous-visionik-v1@ab823f483316f619f091c7a2201249b8ef1f5127`, organiser pack `60b22acaa2deda6b93b18d8af04e178f62a7c561`, engine files and scoring source. Run the stock control and representative authored reset before changing the policy. Use local CPU with the existing engine and reuse the established capture harness. Preserve the champion as its own export.
2. Bind “the nut nearer the tray” and “the nut farther from the tray” to one of two identical M30 nuts and the tray. Existing size-selected tray routing cannot distinguish these twins by size. Use the per-reset fixture reference and check visual departure and tray occupancy before giving the existing grasp and IK executor a target. Preserve the existing pocket and public routes.
3. Compare each arm on the same physical resets. Use both matched instruction/goal changes and deliberate contradictions, a public control and an authored family with distractors. Record first object contact, lift, release and settled seat, wrong-object motion, decoy-seat violations and protective stops. Capture current and goal views, applied commands, score, native latency and hashes. Confirm equal resets and equal arm inputs for each case. Keep development seeds out of the comparison.
4. The active independent learning lane compares frozen Moondream against geometry and generates new training data for a trained ranker comparison. Require blinded object/destination accuracy, calibrated abstention and offline latency measurements before a motor trial. This lane runs independently of the geometry release checkpoint. Qwen3.5-2B and X-VLA 0.9B are separate future options. Reserve the BFL appearance budget for paired trials that show appearance is the bottleneck. Later authored skill priorities are larger bolts and nuts, seat and source decoys, order, edge poses and washer-on-bolt constraints.

## Target policy and coverage

Build one task-conditioned policy across the feasible supplied kit.

1. Read the instruction and three goal photos into one or two desired predicates. Each carries a part, destination and required pose, with any ordering and protection constraints. Keep competing interpretations when the text or views are ambiguous.
2. Register current and goal images per reset and estimate part poses and uncertainty from the three current views and measured arm state. Use geometry as the baseline. Zero-shot Moondream pointing and the trained selector are separately pinned alternatives for corroboration, subject to matched accuracy, wrong-object, abstention and offline latency checks.
3. Compare estimated state with desired predicates. For each pending relation, dispatch reusable pick, reorient, carry, seat and release skills. Protect previously satisfied constraints when planning the next motion.
4. Reobserve after approach, pickup and release. Verify the intended grasp and the released part at rest in the correct seat. Use an additional wrist view or bounded regrasp or realignment when evidence permits. Stop when all predicates are satisfied, no safe confident move remains, or the 60 s cumulative HTTP budget would be exceeded.

Track coverage by M16/M24/M30 bolt, M24/M30/M36 nut, M33 washer and feasible tray, bore, pocket and washer-on-bolt relations. Cross those with left/right/near/far selectors, part and fixture positions, orientations, distractors, room, sequence, paraphrases and conflicting cues. Record true scorer-held completions and wrong-object actions per cell. Test matched public simulation and untouched authored families. Mark unsupported combinations explicitly. The implementation in this milestone covers spatial nut-to-tray selection, while general predicate compilation and verification remain target architecture.

## Hourly decision loop

Start each hour from the last usable champion. Freeze Git trees, pack, calibration or model manifest, dataset parents and case/score revisions before launching. Run local paired experiments on identical starts. Prioritise the scorer's released, at-rest placement hold before precision and speed. Keep verified individual improvements as separate overlays, and compare the combined winners with the champion and the strongest individual arm on untouched confirmation layouts. A regressing or unverified overlay stays quarantined in the decision ledger. Advance a challenger only after demonstrated new completions, retained public success, no extra wrong-object events or stops, and the live 60 s cumulative HTTP `/act` gate. Measure the exact candidate in the offline judged AMD64 image before recommending release. The runtime loads files from `/weights`, writes in `/scratch`, and receives six commanded joint increments in radians with an absolute gripper opening. A native call timer excludes HTTP and is reported separately.

EngineExchange **New Policy Run → Run rules · v8**, user-supplied capture at about 21:50 London on 28 November, sets **60 s cumulative HTTP `/act` per repetition**. Each repetition also has 60 simulated seconds. The dashboard lists v13, a 107.4 GB maximum model, six tasks with four repetitions each, a shared 60-minute cooldown from acceptance, and close at 12:30 London on 29 November. The earlier portal pack printed 90 s and remains the unmodified reference for historical results. The capture showed the slot available at that time. Vikkash verifies current eligibility in the dashboard. A release handoff must give the public GitHub repository, full root-manifest commit, team-owned public ungated Hugging Face repository and full calibration revision as four pinned form fields.

Hand Vikkash the exact code/model/runtime/scorer and evidence pins before any official slot. The first go/no-go review target is 22:30 Saturday, London time. Sunday targets are 09:00 comparison, 10:30 feature freeze and 11:15 acceptance, with the 12:30 cutoff. Keep a deployable champion until the replacement meets the gate. Track each measured update below using the team handoff template.

## Milestone checkpoint

The frozen champion freshly completed both public controls (918164 tray at 96.68, 918166 fixture at 81.64). On released development parent 918161 it repeated the M30 tray and M36 pocket placements, and held on the M36 tray request. The independent wrist audit reproduced the known fitted estimator on six labelled frames and found one false acceptance among 12 non-grasp frames. Keep wrist inference gated to its existing grasp phase.

## Decision ledger

- **Retain** the untouched grey-kit export as champion.
- **Qualify** the spatial selector as an isolated challenger for Vikkash to review. Across both fresh panels it gained seven settled placements with zero losses and preserved both public controls. Keep a distinct confirmation bank unused for comparing combined winners before any replacement of the champion.
- **Quarantine** the previous M36 tray contrast until it has a larger independent confirmation. Preserve its evidence and source pin. Do not add the wrist correction to this panel.

The first development authoring inverted the near/far labels in the robot frame. Quarantine those rows. The corrected evaluator checks the actual distance to the tray against the authored intent before invoking either policy. The fresh local block is 7144201–7144204 across the four public rooms. A disjoint 7144251–7144252 portability block is reserved for bounded Modal CPU shards using the published AMD64 v13 image and the same pack. Keep 7144300–7144399 untouched for later combined-winner confirmation. These are evaluation scenarios with no training use.

The fresh local screen verified **7/8** settled placements versus **2/8**, with five gains, zero losses, zero observed protective stops, decoy displacements, scorer violations or clamps, and identical applied actions on both public controls. The remaining local failure bound the right nut but misread its pose as edge-on and failed to make contact. Nine contradictory requests elicited no contact from the challenger. The champion contacted a nut on four text-only swaps. See the [evidence and reproduction](../../evaluation/challengers/day2_camera_binding/README.md).

The disjoint Modal AMD64 CPU screen verified **3/4** versus **1/4**, with two gains and zero losses. The challenger abstained when it could see only one candidate in the industrial-bay near request. Across both screens, 14 contradictory requests produced no challenger contact. The public and authored HTTP controls used 0.5369 s and 0.3485 s, respectively, in the offline v13 runtime using the prepared snapshot. The organiser self-test passed all ten checks with that snapshot. These results qualify the spatial challenger for review. Broader scene coverage and combined-winner performance remain to be tested.

## Release fields at the 22:30 review

- GitHub repository `https://github.com/vikkash27/reality-check-hack`
- Code revision `c11228afb56e525935cc41873a57bb8172a947c1`
- Model repository `https://huggingface.co/vikkash27/reality-check-adaptive-policy`
- Model revision pending verification of the new upload

The prepared snapshot contains `calibration.npz`, `config.json`, `ATTRIBUTION.md` and a [model card](../../evaluation/challengers/day2_camera_binding/MODEL_CARD.md). Verify those files at the new immutable upload revision before using the slot. The preceding official submission's calibration snapshot remains available as a provenance pin. All adaptation in this candidate is geometric code.

## Active sensing follow-up

Retain the released spatial selector. The bounded wrist overlay gained one M24 development placement but settled 4/12 on untouched layouts versus 6/12 for the frozen selector. The source-only ablation remained at 6/12 and recovered no additional placement. Both overlays stay experimental. The organiser's opt-in force stop and separate flange/workspace/joint limits were enabled for the paired safety replay. Any crossing must be tied to its local phase before advocating hardware use. The Run 166 force warning does not identify its repetition. [Follow-up results and safety evidence](../../evaluation/challengers/active_nut_reobserve/README.md)
