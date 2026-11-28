# DEX-12 incremental source selection

**Keep the existing participant.** The updated head placed the requested nut in the tray in 4/6 fresh trials and completed both requests on one of three shared starts. The prior DEX-16 participant placed 2/6 and completed neither sibling pair. The pocket-only learned head and the untrained RGB rule each reproduced all ten applied action streams of the updated head. The seven added tray labels changed the fitted coefficients but produced no additional placement on this panel. [Matched terminal journals](evidence/terminal.jsonl) · [Summary](evidence/summary.json)

| Frozen participant | M30/M36 tray placements | Both placed on same start | Previous pocket task | Public controls |
|---|---:|---:|---:|---:|
| DEX-16 goal-contrast challenger | 2/6 | 0/3 | 1/2 | 2/2 |
| RGB and geometry rule | 4/6 | 1/3 | 1/2 | 2/2 |
| Pocket-only learned head | 4/6 | 1/3 | 1/2 | 2/2 |
| Incremental learned head with rehearsal | 4/6 | 1/3 | 1/2 | 2/2 |

All 40 native MuJoCo episodes used the stock portal engine with protective stops enforced. There were zero protective stops, contacts with nongoal parts, decoy seat violations or nongoal displacements over 10 mm. The largest nongoal displacement was 0.535 mm. Each credited tray placement ended released, at rest and held for six scorer ticks. The public controls were the washer variant of the stock tray task and the two-part bolt-and-nut fixture task. All four arms completed both with the same applied commands. The panel contains three tray layouts, one pocket layout and two public starts. These are local development results.

## What the learner changed

The frozen participant at `eval/goal-contrast-v2@785ce03` supplied the motor executor, goal registration, inventory candidates and reference participant. The learner changes 518 source-ranking coefficients. A frozen FLUX.3 KinoVAE 1×4×4 patch projection encodes 24×24 right-camera crops of each candidate. The head sees 256 current features, 256 current-minus-goal features and six image/geometry features including estimated size versus requested size, disappearance, and left-view support. The integrated participant receives three current RGB views, three goal RGB views, instruction and proprioception. The original perception and motor loops use the other views and participant feedback. The experiment runs only the native patch projection from FLUX.3. The full KinoVAE and action transformer were outside this experiment.

The initial head fits a pairwise ridge objective on pocket demonstrations. Each visible target is ranked against the other candidates in the same observation. The update fits the residual at the pocket head, penalises movement of its coefficients and rehearses the old examples alongside the new ones. The coefficient change had L2 norm 0.173846. Both heads ranked the demonstrated target first on 21/21 training requests. Both exports reload to exactly the fitted coefficients. The export validates both its model hash and the frozen projection under the weights mount.

At runtime a recognised size request reaches the participant's existing tray or pocket destination checks. The selected visual candidate supplies the grasp XY and pixels for pose fitting. The existing GroundedNut skill consumes that placement and executes the actual pickup, transport and release. The RGB comparator uses right-camera disappearance, left-camera support and size agreement without fitting coefficients.

## Training provenance

| Domain | Considered | Admitted to the head |
|---|---|---|
| Existing replay-verified M24/M36 pocket bank from `data/dex11-m24-teacher@e1d220f` | 8 paired TRAIN layouts, 16 successfully demonstrated requests | 14 requests, six complete pairs and two singletons. Two M24 requests lacked an unambiguous inventory association within 28 mm. |
| New M30/M36 tray variants from the existing scale-public 300-parent fit | 8 TRAIN fixture parents. The stock engine rejected three substituted layouts for fixture clearance before reset. Five valid layouts yielded 10 RGB-teacher terminal episodes. | 7 clean placements, three complete pairs and one M36 singleton across four layouts. Three unsuccessful trials contributed zero labels. |

The 21 admitted requests span 12 contributing layout IDs. The pocket bank is a separate TRAIN-only source. The tray variants use the original room, seed and three measured start positions of authorised parents. The original scene contained two bolts and an M30 nut. The rerender substitutes two nuts and a washer, alternates the assignment of the first two positions, and generates new goals, poses and physics. Across the valid resets, the maximum XY difference from the recorded parent anchors was 0.0046 mm. The original trajectories supply positions and parent provenance only. The tray fit uses labels from successful placements in the **new** geometry. It uses zero original motor-command labels.

The training reader pins the 300-member fit list, the shard index and the pocket manifest. It verifies the pocket JPEG hashes and the two tray siblings' identical initial RGB, proprioception and physics. It checks that each sibling received a distinct goal. Fitting uses the physical target's coordinates only to associate a demonstrated label offline. The shipped selector accepts the public observation and the extracted candidates. Validation, A/B, proxy, release and promotion outcomes were excluded. The development layout and export freeze preceded the terminal comparisons. A complete rebuild independently reproduced the training receipt and both participant and weight hashes. [Training receipt](evidence/fit.json) · [Freeze](evidence/freeze.json)

## Routing and goal sensitivity

The matched trace replay records the actual parser return, selector call and source handed to the motor skill where applicable. It also records the first physics tick with a nonzero applied joint-target increment and verifies the complete applied-command SHA-256 against the original journal. All 40 replays recognised the instruction and matched the original applied commands and terminal outcomes. On six of the updated participant’s ten requests the ranker returned the exact source XY consumed by GroundedNut at tick zero, before the first nonzero applied joint increment at tick one. Two requests held before ranking and two used the existing public routes. [Route and motor traces](evidence/routes.jsonl)

| Updated participant request | Cases | Source ranker and terminal outcome |
|---|---:|---|
| Place the M30 nut in the tray. | 3 | The ranker selected the requested nut before movement. All three placed. |
| Place the M36 nut in the tray. | 3 | On 1240367201 the ranker selected M36 before movement and placed it. On 1240367202 and 1240367203 the tray parser recognised M36, then the occupancy check held before the ranker. The updated participant held for all 1,200 steps without joint motion or contact on both requests. |
| Place the M24 nut in its matching hex pocket. | 1 | The ranker selected the correct source and the motor skill consumed it. The gripper never contacted the nut during the 1,200-step trial. |
| Place the M36 nut in its matching hex pocket. | 1 | The ranker selected the correct source before movement and the motor skill placed it in the pocket. |
| Put the washer in the tray. | 1 | The existing public washer skill routed the request and completed it. |
| Put the smaller of the two bolts in its matching hole, then the nut in its matching hex pocket. | 1 | The existing public fixture skills routed and completed both placements. |

The reset-only intervention held the current scene fixed. On workshop tray parent 1240367201, swapping only the goal images switched the selected nut for either instruction. Swapping only the size word kept the same visual target. On the two other tray parents the M36 goal images triggered the occupancy hold for either text. On the pocket parent, both matching text/image combinations produced the expected target and both contradictory combinations held. This exposes a real limitation in resolving conflicting tray instructions and goal photographs. [Intervention records](evidence/sensitivity.json)

## Reproduce the measured update

Start from this branch. The environment script uses the shared project artifact directory by default. The engine Python needs the stock engine's dependencies and OpenCV 4.13. The script sets the exact portal SDK, calibrated base weights and public camera contract. The pinned pocket JPEGs, scale membership, ledger, and native stem must be available under the documented shared root. Use a new output directory for each run.

```sh
D=training/incremental_goals
export DEX12_RUN="$HOME/.t3/projects/reality-check-hack/.local/incremental-goals/reproduce-v1"
. "$D/env.sh"
"$EPY" -m training.incremental_goals.prepare "$DEX12_RUN"
"$EPY" -m training.incremental_goals.batch train --workers 4
"$EPY" -m training.incremental_goals.fit
cmp "$DEX12_RUN/fit.json" "$D/evidence/fit.json"
cmp "$DEX12_RUN/freeze.json" "$D/evidence/freeze.json"
"$EPY" -m unittest -v training.incremental_goals.test_incremental
"$EPY" -m training.incremental_goals.batch development --workers 4
"$EPY" -m training.incremental_goals.report
"$EPY" -m training.incremental_goals.sensitivity
"$EPY" -m training.incremental_goals.trace --workers 4
PYTHONPATH="$DEX12_RUN/arms/updated:$RC_ENGINE_DIR:$RC_SDK_DIR:$DEX12_SHARED/playground/cv413" \
  "$EPY" "$DEX12_RUN/arms/updated/scripts/selftest.py" --weights "$DEX12_RUN/weights/updated"
make check PYTHON="$EPY"
```

The organiser self-test loaded the updated weights and returned **ALL PASS**, 10 checks. Six focused tests passed, including rejection of a modified head. The final scaffold check ran 283 tests with 14 skips. The measured development panel used 318.4 summed episode-seconds and the rerendered teacher episodes used 63.1 summed episode-seconds on the local Apple M4 Pro. The updated participant's peak cumulative native act time was 0.616 seconds. GPU time was zero. RSS, HTTP request latency and judged-container startup were unmeasured. [Runtime](evidence/runtime.json) · [Self-test](evidence/selftest.txt) · [Focused checks](evidence/focused.txt)

## Immutable export and next task

The private Modal volume `reality-check-flux3-pilot` in environment `main` holds the exact updated participant, weights, original fitted head, freeze, fit receipt and all ten new training journals with their initial public wire packets. The downloaded archive matched the uploaded bytes.

```sh
hash=e511dbb79a211067268280b3eaeeb749c4e61f184859e97424d640764902a5b1
modal volume get -e main reality-check-flux3-pilot "experiments/incremental-goals/$hash.tar" "$hash.tar"
echo "$hash  $hash.tar" | shasum -a 256 -c -
mkdir dex12-v1-export
tar -xf "$hash.tar" -C dex12-v1-export
```

For a subsequent offline **M24 versus M36 tray** update, the command below collects fresh physical teaching labels on the same authorised parent anchors, verifies each terminal episode, reloads the immutable v1 head, and rehearses both earlier domains before fitting. It stops if there is no demonstrated M24 tray label. The command is provided for reuse. The measured fit and panel above are v1 only. A future generalisation claim requires separately reserved and frozen fresh layouts.

```sh
export DEX12_RUN="$HOME/.t3/projects/reality-check-hack/.local/incremental-goals/next-m24-tray"
. training/incremental_goals/env.sh
"$EPY" -m training.incremental_goals.prepare "$DEX12_RUN"
"$EPY" -m training.incremental_goals.next_task "$PWD/dex12-v1-export"
```

DEX-12 core learning handoff. Input commit `f9b931e`, experiment freeze `45e22de`, owned path `training/incremental_goals/`. No dependency or release change. Retain the current candidate. The two held M36 tray requests identify a destination-evidence failure before the learned head runs. A correction there would need its own train-only examples and an independent panel.
