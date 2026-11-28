# DEX-16 edge-on nut grasp

**Retain shipping.** The frozen participant seated three of four upright M24 nuts in four fresh rooms. Shipping and the frozen RGB control seated zero. The candidate also abstained on one flat M24 that RGB placed. It inherited RGB's weaker M36 performance. These regressions fail the [predeclared promotion rule](PROTOCOL.md).

| Fresh transfer request | Cases | Shipping placed | RGB placed | Candidate touched / bilateral lift / placed | Mean score, shipping / RGB / candidate |
|---|---:|---:|---:|---:|---:|
| M24 on edge | 4 | 0 | 0 | 4 / 3 / 3 | 0.00 / 3.14 / 65.44 |
| M24 flat | 12 | 1 | 7 | 6 / 6 / 6 | 7.52 / 52.28 / 44.14 |
| M36 on edge | 4 | 3 | 1 | 3 / 3 / 1 | 61.39 / 23.07 / 23.07 |
| M36 flat | 12 | 9 | 7 | 7 / 7 / 7 | 68.01 / 52.62 / 52.62 |

A touch is any robot geometry touching the requested part at a control-step boundary. A physical lift requires both fingertip pads in contact and at least 20 mm rise from settled reset. Placement requires the correct scorer goal, released and at rest. Each successful transfer episode also passed the organiser's success hold. Four starts per edge stratum give limited coverage.

## Physical diagnosis

The public fixture task uses M30. In development stock episodes 98173003 and 98173004 the upright nut was seated after 176.61 and 177.94 mm bilateral lifts. The two-part tasks failed on the bolt. In 98173003 the bolt skill contacted the large bolt and timed out during orientation. In 98173004 the small bolt ended roughly 50 mm from its seat. On the transfer layouts the failures occurred at different stages. In 98173000 the right-view source was within 14.25 mm of the upright M24. The wrist edge silhouette won by 3.23 pixels, but its 4.81-pixel error crossed the control's 4.0-pixel threshold. RGB held before contact. In 98173004 the wrist rim fit called an upright nut flat. RGB lifted it 187.95 mm in bilateral contact, then released it 10.83 mm from the seat without meeting the pose condition.

The candidate uses two wrist intensity thresholds to compare the M24 drawing to a local silhouette near the right-view source. A decisive edge fit can survive one weak wrist frame at the same centre. The tip uses a closed gripper and a sweep 10 mm below the stock M30 height. The approach and predicted landing are checked on both sides of the bore axis against the side-view inventory. An early development sweep tipped the M24 flat but led the open gripper into the M36. The frozen direction check reversed that sweep on the same layout. Both development edge M24s were then lifted and seated. A fresh wrist observation governs the post-tip pickup. Measured gripper opening must be at most 0.12 during the sweep and in [0.18, 0.36] after closing on the tipped M24. All inputs come from the participant packet. Positions, contacts and rotations from the engine are used only in evaluation.

## Fresh episodes

| M24 edge seed | Room | First contact step | Bilateral lift | Terminal seat error | Score |
|---|---|---:|---:|---:|---:|
| 98173040 | Real cell | 135 | 0 mm | 433.26 mm | 0.00 |
| 98173044 | Workshop | 119 | 182.52 mm | 1.13 mm | 88.70 |
| 98173048 | Industrial bay | 132 | 179.45 mm | 1.07 mm | 88.34 |
| 98173052 | Office | 118 | 178.40 mm | 1.63 mm | 84.73 |

On 98173040 the sweep tipped the nut flat, then the local wrist check abstained. On the three placements the measured gripper opening at lift was 0.2905–0.2920. RGB lifted these same three targets while upright. On flat M24 seed 98173045 two nearby image proposals had disappearance fractions of 0.910 and 0.737. The ambiguity guard held. RGB placed that source. The candidate used the RGB arm's exact action packets on every M36 episode. Shipping completed five individual M36 episodes that RGB and the candidate lost, while the latter gained one. On 98173055 the chosen M36 proposal was nearest the decoy. The wrist check prevented contact. Across all 32 transfer requests the candidate made zero robot contacts with a non-target part.

The Modal CPU replay on 98173040 also tipped the M24 and failed to reacquire it. An additional replay on 98173044, chosen after seeing the native success, reproduced a released placement with a 182.41 mm bilateral lift and score 89.59. Modal RGB lifted that upright M24 185.24 mm and scored 4.17. Shipping touched it and scored zero. These are within-runtime paired resets. Software rendering and native Mac rendering can produce different JPEGs and action packets. The two Linux replays do not add independent seeds.

Across all 40 fresh cases the candidate completed 24 with a mean score of 51.56, RGB completed 22 at 47.78 and shipping completed 20 at 42.48. All eight stock M30 nuts were lifted and seated, including three upright starts. All three arms emitted identical stock actions and completed seven of the eight two-part episodes. On stock seed 98173059 all three touched the non-target large bolt during the bolt skill. Decoys remained clear at every endpoint.

With protective stops enforced, all 120 native episodes recorded zero stops, joint clamps and speed scaling. Candidate peak force was 69.37 N, momentum 4.21 kg·m/s and power 31.15 W. The largest commanded joint increment was 0.028 rad. Peak cumulative in-process act time was 0.6713 s. This excludes HTTP and container startup. The three preliminary Modal development shards were stopped after collecting their first matched cases because native rendering was faster. All six frozen Linux jobs completed. Total sandbox metering across the three apps was 512.56 CPU core-seconds, 768.84 GiB-seconds and zero GPU seconds. The rate-based compute estimate was $0.0253. Judged startup and peak memory were unmeasured.

The [paired comparison](evidence/summary.json) contains all three denominators, scores, parity and per-case gains and losses. Bilateral-contact step counts, first-contact times, stage-transition gripper readings, physical lifts and final scorer states are in the per-arm compressed JSON lines. [Candidate](evidence/candidate.jsonl.gz) · [RGB](evidence/rgb.jsonl.gz) · [Shipping](evidence/shipping.jsonl.gz). The development and Linux records preserve their own runtime and source revisions. [Diagnosis](evidence/development.json.gz) · [Linux CPU episodes](evidence/modal.json.gz) · [Sandbox usage](evidence/modal-usage.json)

## Source, runtime and verification

Core evaluation, Vikkash. Input commit 75ad4f5, candidate and bank freeze 3da5692. The owned directory contains the source overlay, tests, evaluator and results. All three entries load their own exported source in separate processes. The source digests include manifests and participant code.

| Export | Git source | Participant tree SHA-256 |
|---|---|---|
| Shipping | 7dc723c | 89af0a077bef7774df19ccc9b65c1721236b2fda49b2a0c2b17ca6ed2edd18f6 |
| Frozen RGB | 5ee65e4 plus RGB readout from 17e77e6 | 0468d500cf8faced0f79b71bcce6a024ae4c938577600b98985346304b37f133 |
| Candidate | RGB export plus 3da5692 overlay | beca5c7096ada5bedab5177ccb25b7c96f311fc439f006ef46397b17c5067e30 |

All three used the five-file calibration digest 85e21066286a3c1c6a48f8fffec07c144d89fa162c1d1a4134a7e614fefb2a77. Pack 60b22acaa2deda6b93b18d8af04e178f62a7c561, engine image ID sha256:099424b5ca365e5f197f37301ebe0935b0f8a232a02c7ec01eb13351a9b43d17, MuJoCo 4.0.1 and OpenCV 4.13.0. The primary native macOS ARM64 run used the existing transfer scene generator unchanged, two requests per physical layout, and the unmodified public fixture task. All policies received identical reset physics and RGB, goal and proprioception within each case. Transfer siblings shared current observations and differed in the requested size and goal. No data fitting or training took place.

Three focused tests passed, including real goal and instruction swaps, clean selects, unchanged-goal holds, weak and competing sources, blocked sweeps, empty grasps and oversized measured openings. The exact export passed the organiser's local self-test with actual load/act and SDK HTTP checks, 10/10. The scaffold passed 291 tests with 13 skips. The source introduces no new participant dependencies. The research export did not qualify for judged-image deployment or an official submission. The next bounded experiment is to delay sweep clearance gating until an edge has been independently confirmed and to compose the result with shipping's M36 path. That composition requires a new freeze and independent evaluation.

## Reproduction

From this scaffold, point RC_ENGINE_DIR at the current participant-pack engine and RC_WEIGHTS_DIR at the five-file calibration export. Use its Python with NumPy, OpenCV and the repository SDK on PYTHONPATH. The export requires the source commits in local Git. Give each command a fresh output path.

```sh
set -eu
run=$(mktemp -d)
mod=evaluation.challengers.edge_on_nut
export PYTHONPATH="$PWD:$PWD/rc_sdk:${PYTHONPATH:-}"
export RC_SAFETY_STOP=enforce
python -m unittest "$mod.test_edge" -v
for arm in shipping rgb candidate; do
    python -m "$mod.export" "$run/$arm" "$arm"
    python -m "$mod.bench" "$run/$arm" "$arm" fresh > "$run/fresh-$arm.log"
done
python -m "$mod.compare" "$run" "$run/paired"
(cd "$run/candidate" && python scripts/selftest.py --weights "$RC_WEIGHTS_DIR")
make check PYTHON=python
```

For the paired Linux CPU checks, use the authenticated Modal Python with the same pack, source commits and calibration. Each command runs all three arms concurrently.

```sh
python -m "$mod.modal_panel" "$run/linux-40" fresh --shards 40 --only-shard 0
python -m "$mod.modal_panel" "$run/linux-44" fresh --shards 40 --only-shard 8
```
