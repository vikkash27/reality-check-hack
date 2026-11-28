# Camera-only washer rim fallback

The opt-in detector recovered **all eight brass pickups and six of eight tray placements** across four Project Sim poses and two washer geometries. The frozen reference policy never touched a brass-rendered washer on those poses. All twelve grey and public control episodes retained byte-identical action traces and scores. The detector also recovered the washer in the previously failing two-object scene. These are native local results for a scripted controller. The challenger has no official leaderboard or physical-robot score.

| Scene and finish | Frozen placements | Challenger placements | What happened |
|---|---:|---:|---|
| M30, brass, original two poses | 0/2 | 2/2 | Both held lifts exceeded 188 mm. Both scored 94.856. |
| M33, brass, original two poses | 0/2 | 0/2 | Both now lifted and travelled 492–505 mm laterally. They finished 34.98 and 37.07 mm outside the tray target. |
| M30 and M33, brass, two further poses | 0/4 | 4/4 | All four completed after the detector was frozen. Scores ranged from 94.809 to 95.341. |
| Grey M30 and M33, all four poses | 5/8 | 5/8 | All eight action hashes match. |
| Original public bolt/washer task, seeds 0–3 | 3/4 | 3/4 | All four hashes match, including both bolt cases. |
| Two external fasteners together, washer requested | 0/1 | 1/1 | The M30 washer reached the tray, with the aluminium bolt kept out. Score 94.856. |

The first two seed pairs used 93001 and 93003 for development. The independent positions 93005 and 93007 were held until the code was frozen. Seed 93100 came from the earlier mixed-scene failure. All comparisons matched the initial physical state hash. Each episode's scorer predicates, score, action hash, motion measurements and stage transitions are in [the paired report](evidence/paired.json). The largest cumulative local policy-call time across these challenger runs was 0.332 seconds. This excludes simulator stepping and HTTP overhead.

## How selection works

The right-camera current/goal difference localises a changed ring. Its outer boundary and a concentric inner hole must agree with the dimensions of a washer when projected onto the table plane. The new route requires substantial chroma on the rim, which preserves the original neutral-metal handling. Once active, the wrist camera fits both contours across multiple brightness and chroma thresholds. Public end-effector pose supplies the wrist camera transform; the side-camera estimate limits which wrist candidates are eligible. The existing IK controller still handles the grasp, lift, transport and release.

The policy reads current and goal RGB, instruction and public proprioception. It has no simulator handle, target identity, seed, mask or scorer feedback. The benchmark alone reads physical contact and post-step part motion. The broad geometric bounds were exercised on 56 and 60 mm outside diameters. Smaller washers, different cameras, poor contrast and heavily occluded holes remain unverified.

## Use in a separate candidate

To compose the fallback into a prepared export, run:

```sh
python -m evaluation.challengers.washer_geometry.install /path/to/candidate-export
```

Python callers can use `install_washer_detector(export_dir)` from `evaluation.challengers.washer_geometry.install`. It touches only `washer.py` and `washer_rim.py`. It verifies the frozen washer checksum and all substitutions, accepts repeat installation of the same detector, and rejects conflicting controller or detector files. Unrelated candidate modules can have their own revisions.

To reproduce the entire isolated v3 package, use the strict exporter:

```sh
python -m evaluation.challengers.washer_geometry.export "$FROZEN_V3" "$NEW_EXPORT"
python -m unittest discover -s tests -p test_washer_geometry.py -v
```

The deployable local export is `.local/washer-geometry/v1/`. Its unchanged frozen calibration is under `.local/releases/kazy/`. The official self-test ran with the actual weights in the offline local ARM64 policy image `sha256:44c732f59be0be553e9ed6a1b2094f01d6065a0394280f4b6038f02816a40375` and passed 10/10. The submission runtime uses AMD64. [Self-test output](evidence/arm64-selftest.txt)

For physical reproduction use the original native engine interpreter, the pinned OpenCV environment, and the converted Project Sim sources. Change `--policy` to the frozen v3 export for the reference run. Every run must use a fresh output file. The raw reports remain under `.local/washer-geometry/`.

```sh
python -m evaluation.challengers.washer_geometry.benchmark \
  --sources .local/projectsim-transfer/v1/sources --policy "$NEW_EXPORT" --weights "$KAZY_WEIGHTS" \
  --panel external --seeds 93005 93007 --out /tmp/washer-rim-external.json
```

The other panels are `matrix` with seeds 93001 93003, `public` with 0 1 2 3 and `mixed` with 93100. The checked-in champion and final seed bank were untouched. Results for the frozen policy and the source assets' attribution appear in the [original Project Sim transfer probe](../../../data_pipeline/projectsim_transfer/README.md).
