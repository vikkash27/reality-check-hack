# Camera-guided release for a held washer

On four fresh grey M33 starts, the frozen rim controller completed **0/4** and this release controller completed **2/4**. Two previously failing checks also recovered, public seed 1 and development-control seed 93007. All six previously successful comparisons stayed successful. Each pair used the same 20 Hz native MuJoCo reset, room, cameras, calibration, public observation contract and scorer. The final and promotion banks were untouched.

![Real matched terminal simulator camera views for the newly completed episodes](evidence/fresh-placements.jpg)

| M33 fresh seed | Room | Frozen native score | Release native score | Observed outcome |
|---|---|---:|---:|---|
| 93201 | Workshop | 3.61 | 3.61 | The wrist fit did not confirm the held ring. The original actions and miss reproduced. |
| 93203 | Office | 0.00 | 0.00 | The original pickup entered its missing-target state. The release phase was never reached. |
| 93205 | Industrial bay | 4.02 | 101.67 | Released and settled inside the tray by step 189. |
| 93207 | Real cell | 4.10 | 101.67 | Released and settled inside the tray by step 189. |

On the two development misses, 93001 and 93003, completion rose from 0/2 to 2/2. Grey M33 checks at 1, 3, 93005 and 93007 improved from 2/4 to 4/4. The two grey M30 controls remained 2/2, and the two brass M30 controls remained 2/2 with byte-identical actions. These fourteen runs comprise development, prospective and regression groups with different selection criteria. The four-seed prospective result is the relevant estimate for new cases. A second capture pass reproduced all prospective action hashes and final scorer measurements before saving the terminal photographs. [Scores, checksums, individual predicates and phase transitions](evidence/paired.json)

## What failed

At transfer completion, the two original failing M33s were within about 2.3 mm of the native tray centre. The native journal compared the public arm pose, camera-estimated tray and measured object pose at policy-call boundaries. On seed 93003 the washer slid approximately 80 mm to one side during descent before the command to open. On seed 93001 it remained pinched as the arm stalled near the fixture, then moved sideways. The baseline terminal tray-distance errors were 25.37 and 36.65 mm respectively.

The new controller looks for a held washer after completing the transfer. It projects candidate inner and outer circles into the wrist RGB using the measured public palm pose and frozen wrist calibration. It requires evidence for both boundaries. The fit is limited to an observed carry posture and the measured gripper must indicate occupancy. Once confirmed, it adjusts the XY release waypoint by the estimated object-to-palm offset, keeps the palm at least 232 mm above the table alongside the fixture wall and relaxes the squeezing command from the measured opening during release. The prior pickup and transport controller supplies the path. A low-confidence fit retains its original behaviour. The existing brass-rim route is excluded because the prior experiment verified its successful release.

A high-clearance release with the XY correction and the old grip command recovered only one of the two development failures at both 243 and 305 mm. With the frozen grip relief, disabling the small XY offset also completed both development episodes. The measurements support relief of the closing grip during a visually confirmed release. They do **not** isolate a completion gain from the 0–2 mm XY offsets or a unique optimum clearance. The native score, which requires release, rest and a sustained hold, decides success. Privileged part positions are captured only by the offline evaluation journal.

## Integrate and reproduce

Run the rim detector installer first. This module then changes only `washer.py` and supplies `washer_release_servo.py` in the chosen candidate export.

```sh
python -m evaluation.challengers.washer_geometry.install "$CANDIDATE"
python -m evaluation.challengers.washer_release.install "$CANDIDATE"
```

The Python API is `install_washer_release(export_dir)` in `evaluation.challengers.washer_release.install`. The frozen adapter SHA-256 is `e47cce8cb20cc4905dc9d0391cf680b6992bc2c5e8e8e1ef538508131c14ac23`; its release module SHA-256 is `fe9685c5fbf970855942708a3315bf78fe7959b28c86928564171c144642f6f4`. The locally prepared export is `.local/washer-release/candidate-rev3/`. The isolated offline ARM64 policy image ran the official self-test with the real calibration and returned 10/10, ALL PASS. Judging runs on AMD64. [Self-test output](evidence/arm64-selftest.txt)

Use the official practice-engine Python, the existing OpenCV runtime, and the frozen calibration. Use new output directories. The benchmark's `fresh` panel preassigns one distinct seed and named room per row above. Other panels are `dev`, `regression`, `m30grey` and `brass`. Repeating the command with the prior rim-only export yields the matched reference. JPEG captures, detailed per-call scorer journals and reproducible reports remain in `.local/washer-release/`.

```sh
python -m evaluation.challengers.washer_release.benchmark \
  --policy "$CANDIDATE" --weights "$KAZY_WEIGHTS" --sources .local/projectsim-transfer/v1/sources \
  --out /tmp/washer-release-fresh --panel fresh --frames
python -m unittest discover -s tests -p test_washer_release.py -v
```
