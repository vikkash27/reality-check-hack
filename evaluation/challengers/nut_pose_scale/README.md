# DEX-16 nut pose and pinch

The frozen challenger completed 7/16 authored nut placements against 5/16 for shipping. M24 accounted for all three gains. An edge-on M36 accounted for the one loss. Keep the incumbent as champion pending a larger independent comparison.

| Fresh physical task | Shipping completed | Challenger completed | Mean score, shipping → challenger |
|---|---:|---:|---:|
| M24 matching pocket | 0/8 | 3/8 | 0.000 → 35.094 |
| M36 matching pocket | 5/8 | 4/8 | 54.349 → 43.008 |
| Public smaller bolt and M30 nut | 2/2 | 2/2 | 78.962 → 78.962 |

The public M30 cases emitted identical action streams across both policies. The eight authored layouts used four rooms, both nut sizes and one additional decoy per layout. Each pair had identical initial physics, current camera images and proprioception. Switching the instruction and goal changed which nut belonged in which pocket. Both policies started from identical observations for each case. The evaluator verified bilateral pad contact, lift and released placement at rest through the scoring hold for every success. All candidate endpoints had clear decoys. The three M24 gains lifted 185.54–186.71 mm while both pads touched the nut. Five M24 cases abstained at source identification. On 905614 the challenger abstained after the local M36 wrist fit failed, and the incumbent successfully placed that nut.

The matched replay of layout 905612 shows the original controller missing the M24 nut and the challenger lifting it 186.38 mm and releasing it in its pocket at step 232 for 98.71 points. Both action streams reproduced the frozen panel. [Watch the side-by-side replay](replay/m24-before-after.mp4) · [View the four-stage stills](replay/m24-contact-sheet.png) · [Replay hashes](replay/record.json)

## Development observation and repair

The 12 development layouts 904310–904321 supplied 24 matched episodes. The shipping teacher completed 0/12 M24 and 8/12 M36. On 904310 the current right-view source covered pixels (196, 284) through (217, 309). Of its segmented pixels, 98.4% changed in the M24 goal. The projected M24 pocket at (266, 139) had a 31.5% changed fraction in a 17×17 patch. Both other pockets returned zero. Switching to the M36 goal moved that evidence to (274, 159), at 46.0%. Source and destination selection still abstain when ambiguous.

The M30 side fit called this M24 on-edge. In the physical baseline replay it made two pushes with zero contact. The M24 drawing fit called it flat. At step 32 the local wrist silhouette and bore fit favoured flat by 2.88 pixels. The challenger pinched, lifted and released it in its matching pocket. Diagnosis and code changes used only development layouts.

The overlay scales the bore, chamfered outline, thickness and centre height by part size and posture. The wrist check requires either a matching flat rim near the fitted centre or a low-error fit with separation from the competing posture. It clears stale side evidence before allowing an edge push, and scales pinch and release heights to the drawing. Inference receives only the participant observation. Engine geometry, contacts and state are confined to evaluation. The tested specialization covers grounded M24 and M36 pocket placements. Source-selection coverage and M36 edge reacquisition remain open.

## Source and acceptance

Evaluation lane, core implementation under Vikkash's integration ownership. The source overlay, tests and measurements live in this directory. The scaffold started at `b53b91fca9254a34f7662fe79738d073516f79d0`. The kit-grounding module came from `b9b7b5531e3e7d0c97b92d8737be1646fa862540` and was already in the shipping export. Frozen evaluation and overlay commit `f91ce348e103418be0e9061b8071f738bf952020` preceded the fresh runs.

| Artifact | Revision or SHA-256 |
|---|---|
| Shipping Git | `7dc723c6ce81fac35d72a179f6be42bc5663d0c3` |
| Shipping participant source | `89af0a077bef7774df19ccc9b65c1721236b2fda49b2a0c2b17ca6ed2edd18f6` |
| Git candidate, runtime/dex16-nut-pose-scale | `5ee65e40d5bf6f3ab16800a587aed3b52e8e7fed` |
| Rebuilt candidate participant source | `6244f71870d5347b11ec637df2f56eb212423f84d58a1cc956a31233a28350cf` |
| Source patch | `2b91fc507eb4d52388142a3718a9e820725fa9bf7df63aa6423bc637b14ce1dd` |
| Shared five-file calibration snapshot | `85e21066286a3c1c6a48f8fffec07c144d89fa162c1d1a4134a7e614fefb2a77` |
| Development window manifest | `c1c5920e2b233f63de5622cda8dd34fa470c317a00a6eae6906940267e4b6d80` |
| Organiser pack | `60b22acaa2deda6b93b18d8af04e178f62a7c561` |

Run from the scaffold root with the pack engine environment, OpenCV, the participant SDK on PYTHONPATH and the calibration snapshot at RC_WEIGHTS_DIR. RC_ENGINE_DIR selects the pack's engine directory. Use a new output directory.

```sh
set -e
run=$(mktemp -d)
mod=evaluation.challengers.nut_pose_scale
mkdir "$run/shipping"
git archive 7dc723c6ce81fac35d72a179f6be42bc5663d0c3 | tar -x -C "$run/shipping"
python -m "$mod.export" "$run/candidate"
python -m unittest "$mod.test_scale" -v
python -m "$mod.bench" "$run/shipping" "$run/shipping.json"
python -m "$mod.bench" "$run/candidate" "$run/candidate.json"
python -m "$mod.compare" "$run/shipping.json" "$run/candidate.json" "$run/paired.json"
python -m "$mod.bench" "$run/candidate" "$run/enforced.json" --safety enforce
(cd "$run/candidate" && python scripts/selftest.py --weights "$RC_WEIGHTS_DIR")
```

The archive of the pinned release matched the evaluated source digest. The official local self-test passed 10/10 including actual load and act. Three focused tests passed. The scaffold check passed with the practice-engine Python, 271 tests and 10 skips. The machine's separate minimal scaffold environment lacks NumPy.

The CPU evaluator used native macOS ARM64, MuJoCo 4.0.1 and Python 3.11.15. Across all 18 candidate runs the largest commanded increment was 0.028 rad, all gripper targets were in [0, 1], and the engine recorded zero joint clamps, speed scaling or protective stops. Repeating with force-stop enforcement produced identical actions, contacts, scores and terminal states on all 18 cases. The measured force, momentum and power peaks were 60.01 N, 4.04 kg·m/s and 41.87 W. Maximum cumulative in-process act time in the enforced pass was 0.347 s. Native timing excludes HTTP, judged-image startup and memory. GPU spend was zero. Competition submission and judged-image qualification are outside this run.

[Paired terminal evidence](paired.json) includes reset hashes, action hashes, bilateral lifts, placement flags, exact scores and bounds. The next independent test can evaluate an M24-only specialization against the incumbent M36 route on previously untouched layouts.
