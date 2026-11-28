# DEX-10 grasp repair

**Reject the guard for release.** The live guarded FLUX policy lifted one previously missed diagnostic bolt and placed none. On four prospective poses it lifted and placed 0/4, the same as unguarded FLUX. The grey-kit classical candidate placed 4/4. These results support preserving the classical release path. The prospective poses remain evaluation data.

## Implementation and attribution

The guard wraps an action proposer. On supported single-bolt or single-washer tray instructions it finds changed neutral components between the reset right-side current and goal JPEGs. It projects these components onto a tabletop plane and requires exactly one plausible source. Once moving, it refines the source from the wrist image and public palm pose. Its close decision uses measured palm position and orientation, wrist-confirmed source, and the projected commanded pose throughout the learner's proposed chunk. The close must keep the jaws within 10 mm laterally and 9 mm vertically of the grasp.

An early close switches command ownership to geometric IK. The repair approaches with jaws open, aligns, closes, checks the measured opening for a plateau, and lifts. After 60 mm of measured **palm** rise with occupied-looking jaws it returns control to the learner. An already aligned close passes through. Only the evaluator measures contacts, part lift and success. A plateau or a rising palm alone cannot establish acquisition. The frozen FLUX metric itself still includes its original public-step feature. The guard uses the step for duplicate response caching and reads no task ID, seed, simulator labels or phase clock.

The geometric controller can struggle with a leaning part, occlusion, false neutral components and a thin ring grasp. Its current side prior uses nominal extrinsics. A stale wrist estimate can survive into descent. The implementation is an evaluation challenger, with no route into the release entry point.

## Registered comparison

The protocol was committed at `ff49ee0` before rendering the four fresh layouts. The guard, engine harness and focused tests were frozen at `6a9e9ad`. All variants use the public three-view `bolt_to_tray` scene with a 360-step diagnostic ceiling. The independent bank contains bolts 4906312 and 4906314 and washers 4906313 and 4906315. Known missed parents 10038, 861214 and 861222 are diagnostics. Each native paired panel checks both the initial physics hash and all six JPEGs. Separate platforms can render a different image for the same seed.

## Live FLUX and matched classical controls

The original native FLUX trunk and verified specialist overlay loaded once in the offline AMD64 v13 environment. Each of the 16 fresh rollouts fed newly rendered observations to the relevant controller after each action chunk. All four controller variants started from identical physics and six-image hashes on each parent. Three more runs tested the live guarded controller on the original misses. Their initial physics and RGB hashes matched the original archived unguarded runs exactly.

| AMD64, four fresh parents | Actual pad contact | Contact lift ≥30 mm | Completed placement | Protective stops |
|---|---:|---:|---:|---:|
| Frozen native FLUX | 0/4 | 0/4 | 0/4 | 3/4 |
| Frozen native FLUX plus guard | 2/4 | 0/4 | 0/4 | 0/4 |
| Run 88 classical | 3/4 | 3/4 | 3/4 | 0/4 |
| Grey-kit classical | 4/4 | 4/4 | 4/4 | 0/4 |

The guarded controller abstained at reset on both bolts. On the washers it vetoed the learner's close at steps 0 and 18, issued its own close at 52 and 50, and made bilateral pad contact one step later in each run. On 4906313 the measured opening settled near 0.073 after the commanded close, the guard opened the jaws, and the part remained on the table. The classical controller settled near 0.446 before raising the same washer 194 mm. This shows why a contact event alone cannot establish a grasp. The four guarded rollouts issued 18 learner steps, 116 IK steps, and 1,306 stationary open steps. The lower stop count came largely from abstention. Neither FLUX variant earned fresh points or made any decoy contact. [Washer command, opening and contact plot](evidence/washer-contact.png) · [Native episode results](evidence/native.json) · [Native step journals](https://github.com/vikkash27/reality-check-hack/blob/cfc5e4931d411c6cd73168fda4043728e4fc0b63/evaluation/challengers/grasp_evidence/evidence/native-traces.zip)

| Original diagnostic miss | Original FLUX first close | Guarded first close | Guarded physical outcome |
|---|---:|---:|---|
| 10038 | 12 | 84 | Pad contact at 88. IK lifted 67.4 mm. FLUX resumed at 108, bilateral-contact lift peaked at 72.4 mm, and the arm crossed the left safety plane at 153. |
| 861214 | 42 | 182 | Geometry commanded close, registered no target contact, then reopened on empty-jaw evidence. |
| 861222 | 0 | None | No matched source at reset. The guard held open throughout. |

The original unguarded learner had zero target contacts and zero placements across these three parents, with one protective stop on 861222. The guard also had one diagnostic stop, on 10038. The new lift belongs to a hybrid trajectory whose acquisition was controlled by geometry. The unchanged head has shown no gain in independent placement. [Archived comparator results](../../../training/evidence/fastener-phase-ace7ebde2ec9/episodes.json) · [Verified historical pairing](evidence/native-run.json)

The job exited normally after **169.7 metered GPU-seconds** on one RTX PRO 6000. It waited 192.7 seconds in queue and loaded the model in 49.3 seconds. Estimated compute cost was $0.24 using the team's recorded sandbox rates. Unguarded fresh class-call p95 ranged from 172 to 181 ms including the simulator-to-learner subprocess exchange. HTTP transport and peak memory were not measured. All 19 complete native step journals were retrieved and SHA-256 verified from the private volume under `runs/grasp-evidence-1b7c00eaf47d/`. [Launch, source hashes and usage](evidence/native-run.json)

## Local ARM64 physics

| Controller | Known misses: contact lifts ≥30 mm | Known misses: placements | Fresh poses: contact lifts ≥30 mm | Fresh poses: placements |
|---|---:|---:|---:|---:|
| Frozen state-and-clock ablation | 1/3 | 0/3 | 0/4 | 0/4 |
| Same ablation plus guard | 2/3 | 0/3 | 0/4 | 0/4 |
| Run 88 classical, `0e70938` | 1/3 | 1/3 | 3/4 | 3/4 |
| Grey-kit classical, `7dc723c` | 2/3 | 2/3 | 4/4 | 4/4 |

On 10038 and 861214 the geometry commands lifted the bolt 66.9 and 65.8 mm during robot contact. After handback, contact lift peaked at 116.0 and 119.8 mm, then both runs hit flange-speed stops. The unguarded ablation produced neither stop. On both fresh bolts, multiple source candidates caused an open stationary hold throughout. On both fresh washers, both pads touched the part, measured opening collapsed, the guard reopened, and lift remained below 1 mm. The geometry-only classical candidate placed both washers. All 28 episodes have paired reset digests. [Episode results](evidence/cpu.json) · [Step-level commands, measured openings and contact geoms](https://github.com/vikkash27/reality-check-hack/blob/cfc5e4931d411c6cd73168fda4043728e4fc0b63/evaluation/challengers/grasp_evidence/evidence/cpu-traces.zip)

The same-image tests kept the proposed close and synthetic source estimate fixed. Moving only the measured palm laterally by 90 mm changed the issued action from the learner's close to the open IK correction. Two plausible image components triggered abstention. In the seven real CPU resets, an unsupported instruction and an unchanged goal image triplet each yielded 7/7 stationary open holds. Four uniquely matched resets also passed the numerical near/far check. The physical comparison uses complete newly rendered observations at every call.

### Archived native command diagnosis

We also reapplied the previously recorded **FLUX commands** for the three diagnostic parents on Mac MuJoCo. When geometry changed the trajectory, we stopped at the next request for a fresh learned prediction. The unguarded recordings reproduced first close at 12, 42 and 0, with zero pad lift each. On 10038 the guard vetoed close at 12, issued close at 84, reached bilateral pad contact at 89, and lifted 69.2 mm by handback at 108. On 861214 it intercepted close at 42 and never aligned for contact before step 360. On 861222 source matching abstained at reset. The archived-prefix experiment never evaluated a learned placement after correction. [Prefix outcomes](evidence/diagnostic-prefix.json)

## Reproduction

The CPU interpreter used Python 3.12, MuJoCo 4.0.1, NumPy 2.4.6, Pillow 13.0.0, OpenCV 5.1.0, PyTorch 2.15.0 and safetensors on macOS ARM64. Extract the external current practice pack and both exact participant Git trees into separate directories. Point `RC_WEIGHTS_DIR` at the two calibration files from `Kazybek/dexterous-visionik-v1@ab823f483316f619f091c7a2201249b8ef1f5127`. The frozen state-only weights and native head reside on `reality-check-flux3-pilot` under `runs/fastener-phase-ace7ebde2ec9/`. The hashes in [the protocol](protocol.json) identify both heads. See the [original learner handoff](../../../training/evidence/fastener-phase-ace7ebde2ec9/README.md) for base weights, feature extraction, model supervision and original AMD64 results.

From the repository root, with `GRASP_PACK`, `KIT`, `RUN88`, `STATE_HEAD`, `RC_WEIGHTS_DIR` and a new `OUT` directory set:

```sh
scope=evaluation/challengers/grasp_evidence
export PYTHONPATH="$KIT:$PWD:$PWD/rc_sdk:$GRASP_PACK/engine"
python -m unittest discover -s tests -p test_grasp_evidence.py -v
for mode in state state_guard classical_kit classical88; do
  tree="$KIT"
  if [ "$mode" = classical88 ]; then tree="$RUN88"; fi
  for seed in 10038 861214 861222 4906312 4906313 4906314 4906315; do
    PYTHONPATH="$tree:$PWD:$PWD/rc_sdk:$GRASP_PACK/engine" \
      python "$scope/rollout.py" "$mode" "$seed" "$OUT" --state "$STATE_HEAD"
  done
done
python "$scope/summarize.py" "$OUT" "$OUT/../cpu.json"
```

For the prefix experiment, copy each frozen native `flux-<seed>/trace.json.gz` into `$ARCHIVES/<seed>/`. Save the sorted integer basenames of its per-decision JPEGs as `starts.json` alongside it. Run `python "$scope/prefix_diagnostic.py" "$ARCHIVES" "$OUT/../prefix.json"` using the grey-kit export. The native GPU launcher is `python -m evaluation.challengers.grasp_evidence.launch --pack "$GRASP_PACK" --cache "$PILOT_CACHE" --calibration "$RC_WEIGHTS_DIR" --output "$NEW_OUT"`. It uses one offline sandbox with a 280-second lifetime and no retries. Each invocation starts a new paid experiment.

## Handoff

- **Task / owner / lane** DEX-10 follow-on, Vikkash Sureshkumar, Codex core evaluation. Input `f0a86eb`, current pack `60b22ac`, guard freeze `6a9e9ad`, GPU launcher `85f75dd`.
- **Owned files** This directory and `tests/test_grasp_evidence.py`. Branch `eval/dex10-grasp-evidence`. Runtime dependencies come from the pinned exports. No new release dependency.
- **Verification** Focused tests passed 3/3 with the grey-kit export. The scientific environment's `make check` ran 277 tests, with 11 optional skips. The separately run three guard tests require the kit export on the import path.
- **Release boundary** Direct native participant-class evaluation, offline prefix replay, and test counterfactuals are identified separately. HTTP timing, exact exported guard self-test, the 1,200-step judged horizon, and hidden-task scoring remain unmeasured.
- **Next experiment** Develop width-sensitive grasp verification on separate training parents with positive and negative wrist examples, and measure its effect on post-lift decisions. Use a new prospective panel for any changed controller.
