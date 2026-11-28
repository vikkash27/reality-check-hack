# DEX-16 grey kit target selection

**Decision.** Keep this as an evaluation challenger. It recovered a known ordered-fixture stall and completed one new size-selected nut placement. M24 execution remains unreliable.

| Current-pack physical panel | Submitted 0e70938 | Integrated handoff | Challenger |
|---|---:|---:|---:|
| Two fresh layouts, each requesting M24 and M36 separately | 0/4 | 0/4 | 1/4 |
| Two additional fresh ordered layouts | 2/2 | 2/2 | 2/2 |
| Known clipped-fixture failure, seed 746700 | 0/1 | 0/1 | 1/1 |
| Fresh public regressions, two starts per task | 3/4 | 4/4 | 4/4 |

All three sources used the same initial physics, six-view hashes, instructions, weights and seeds per case. Each pair of different nut goals also shared its initial physics hash. The engine applied every action until success, an enforced stop or the 1,200-step horizon. Its safety box, J1/J3 limits and instantaneous 0.6 m/s flange check were active. Force, momentum and power used the published measurement mode. There were zero protective stops across 33 episodes. Peak reported challenger force was 43.19 N. Public and fresh ordered action hashes matched the integrated handoff in all six cases. The fourth public success was already in the handoff.

## Changes

The export extends the existing fastener router with a complete single-placement grammar for explicit nut sizes and relative size or distance from the tray. The side-camera silhouette matcher reuses the original fastener models, rescaling the M30 nut by the published ISO dimensions for each kit nut. Stationary candidates participate in relative selection. The selected source must disappear in the goal, and newly visible grey material must identify the corresponding M24, M30 or M36 pocket in the registered fixture. Ambiguous sources and conflicting goal pixels cause a hold. Existing nut motion and wrist-refinement code executes the placement.

For ordered tasks, the handoff already estimates fixture pose from a clipped wrist silhouette. The previous second tray check could discard that estimate. The export now recovers the tray centre from the same registered pose and the published fixture offset.

## Outcomes

- On layout 918161, “the larger nut” reached the M36 pocket in 240 steps for 93.83 points. Replacing the instruction with “the smaller nut”, M24 or M30 while holding all six JPEGs fixed produced zero arm increments in focused tests.
- On both M24 trials, image selection identified the correct nut and pocket. The inherited M30 pose/grasp controller treated the flat M24 as upright, attempted two pushes and recorded no contact. On layout 918160 the M36 source was unresolved and the challenger held. None of the four new trials contacted a distractor or recorded a decoy violation.
- Diagnostic seed 746700 completed both ordered goals in 1,003 steps for 76.38 points. Estimated destination errors were 1.75 mm for the pocket and 1.97 mm for the bore. Both comparison sources held for all 1,200 steps.
- Tray proximity was checked at selector level. Physical coverage here is limited to two room/layout combinations for size-selected nut tasks. No hidden-task score or judged-runtime result is available.

## Reproduction

Run from repository revision b53b91f with this directory applied. Use a local CPU environment with MuJoCo 4.0.1, NumPy, OpenCV 4.13.0, and the pack's SDK. Set the following shell variables to local paths before running. PACK points to published practice revision 60b22acaa2deda6b93b18d8af04e178f62a7c561. SUBMITTED points to a clean participant checkout at 0e7093872f5d566e50d3d9917dfa797b77c45910. HANDOFF points to the Run 88 integrated local-candidate. RC_WEIGHTS_DIR points to Kazybek/dexterous-visionik-v1 at ab823f483316f619f091c7a2201249b8ef1f5127. OUT is a new temporary directory. The comparison tool checks input participant hashes.

```sh
export RC_ENGINE_DIR="$PACK/engine" RC_WEIGHTS_DIR
export PYTHONPATH="$PWD:$PACK/starter/rc_sdk:${PYTHONPATH:-}"
mkdir -p "$OUT"
prefix=evaluation.challengers.kit_grounding
python -m "$prefix.export" "$HANDOFF" "$OUT/challenger"
PYTHONPATH="$OUT/challenger:$PYTHONPATH" python -m unittest -v "$prefix.test_choice"
for panel in diagnostic authored public; do
    python -m "$prefix.gate" "$SUBMITTED" "$panel" "$OUT/submitted-$panel.json"
    python -m "$prefix.gate" "$HANDOFF" "$panel" "$OUT/handoff-$panel.json"
    python -m "$prefix.gate" "$OUT/challenger" "$panel" "$OUT/challenger-$panel.json"
    python -m "$prefix.compare" "$panel" "$OUT/submitted-$panel.json" \
        "$OUT/handoff-$panel.json" "$OUT/challenger-$panel.json" > "$OUT/paired-$panel.json"
done
(cd "$OUT/challenger" && python scripts/selftest.py --weights "$RC_WEIGHTS_DIR")
```

The files in `evidence/` contain the checked comparisons with selected identities, fitted seat errors, action hashes, contacts, scorer outcomes, hold/failure reasons and safety peaks. Action times are native in-process calls, up to 0.71 s cumulative for the challenger. HTTP rollout latency, judged-image startup and memory were unmeasured. The official host self-test loaded the actual snapshot and returned 10 passes and ALL PASS. The four focused tests passed. The scaffold check ran 271 tests with 10 skips.

**Handoff.** DEX-16, evaluation lane, Vikkash integration owner, Codex implementation. Input scaffold b53b91f. Owned paths are confined to this directory. Local CPU only. No new dependency or official submission. The next isolated control question is whether size-aware wrist pose refinement can distinguish a flat M24 from an edge nut before the first push.
