# Combined camera-guided policy

Release source at `c30e517` composes the guarded fixture executor, image-grounded fastener placements, bolt tray controller and colour-tolerant washer detector. It loads Kazy's pinned calibration. A programmed router chooses a manipulation sequence, then current images and measured joints determine the targets and corrections. FLUX and the learned waypoint challenger have separate exports.

| Full-horizon native panel | Guarded completions | Combined completions | Mean score, guarded → combined |
|---|---:|---:|---:|
| Public tray, seeds 100–131 | 13/32 | 21/32 | 40.66 → 64.63 |
| Public fixture, same seeds | 23/32 | 23/32 | 57.66 → 57.66 |
| Public tray, prospective seeds 400–415 | 7/16 | 9/16 | 43.38 → 54.92 |
| Authored nut to tray, four rooms | 0/4 | 4/4 | 0 → 95.65 |
| Authored nut then bolt, four rooms | 0/4 | 3/4 | 0 → 59.70 |

All public pairs had equal initial physics hashes. The fixture actions matched byte for byte on all 32 cases. The composed export also reproduced the standalone fastener challenger's action hashes on all eight authored cases. Those eight had already been evaluated on the component and count as composition regression cases. A separate two-case probe exposed unrecognised bin and stacking instructions. [Matched source, reset, action and score records](evidence/native_pairs.json) · [Blind transfer probe](../combined_transfer_probe/README.md) · [ARM64 contract self-test](evidence/arm64-selftest.txt)

## Reproduce

Use the participant Python with OpenCV and the pinned Kazy release cache, from the repository root. Choose fresh output paths.

```sh
python -m evaluation.challengers.combined.export /tmp/combined-source
python -m evaluation.challengers.fixture.benchmark --combined --task bolt_to_tray --seeds $(seq 100 131) --out /tmp/combined-tray.json
python -m evaluation.challengers.fixture.benchmark --combined --task bolt_and_nut_to_fixture --seeds $(seq 100 131) --out /tmp/combined-fixture.json
python -m evaluation.challengers.fastener_goals.benchmark --combined --bank fresh --output /tmp/combined-authored.json
```

For the guarded comparison substitute `--guarded` for `--combined` in the public benchmark. To record camera, action and score timelines add `--journal-dir` with an unused directory.
