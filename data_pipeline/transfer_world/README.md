# Native MuJoCo transfer bank

312 seeded cases use the supplied UR12e, Robotiq 2F-140 and three camera roles. The 288 team cases run on a compact tabletop built on the pack's assembled robot. The remaining 24 use the two supplied public tasks through the original TabletopEnv, including its parts, fixture, placements and scoring. These are local transfer experiments.

| Split | Cases | Manipulated team geometry | Source task families |
|---|---:|---|---|
| Development | 216 | Block, brick, puck, rod | Bin drop, raised platform, recovery from a wrong bin, colour sorting, ordered pair, smaller-object selection, rod alignment, retrieval behind a screen. Also includes 12 public tray and 12 public fixture starts. |
| Validation | 48 | Sphere, peg | Sphere into a cup and upright peg into a socket |
| Final | 48 | Open cup, barbell | Stack two loose cups and lay a barbell lengthwise in a cradle |

Each team family has 24 cases. Its final variant physically anchors the required object to the start. Its goal photographs depict the counterfactual requested finish. Exclude these 12 cases from feasible completion denominators and positive demonstration collection. The remaining 300 cases are intended to be achievable. The released goal for every movable team case passed a physics hold after direct placement. Actual controller success requires a manipulation rollout. The family, geometry, feasibility label and goal poses belong to evaluator metadata.

Team cases vary part colour, pose, optional movable clutter, tabletop tint, light intensity and side camera position. Matching tasks counterbalance source and destination side. An occlusion screen blocks the right tripod's ray to the object centre in all 24 retrieval cases. The audit checks that another view still sees its centre. Wrong-bin recovery starts with the part resting inside the incorrect bin.

## Run

Use the Python environment from the participant engine with MuJoCo, NumPy and Pillow. On the verified Mac, run these commands from the repository root. The audit requires a fresh output path.

```sh
export RC_ENGINE_DIR="$PWD/.local/contestant-pack/engine"
sim_python="$HOME/Downloads/reality-check-practice/engine/.venv/bin/python"
"$sim_python" -m unittest discover -s tests -p 'test_transfer_world.py' -v
"$sim_python" -m data_pipeline.transfer_world.audit --output .local/transfer-world/reproduction --views all
cmp data_pipeline/transfer_world/evidence/manifest.jsonl .local/transfer-world/reproduction/manifest.jsonl
```

The export contains one directory per case with three initial and three goal JPEGs. Each manifest row records case identity, actual objects and goal poses, action-probe state hashes, JPEG hashes, and the outcome of the staged finish where applicable. The coverage summary records engine provenance, package hashes and counts. For faster physics-only checks, pass `--views none`. The resulting manifests omit the image digests.

## Python interface

```python
from data_pipeline.transfer_world import TransferWorld, cases

case = next(c for c in cases() if c.family == "bin_drop" and c.feasible)
with TransferWorld(case) as world:
    world.reset()
    observation = world.observe()
    outcome = world.step([0, 0, 0, 0, 0, 0, 1])
    world.export_views("example-views")
```

- Pass only `observe()` to the controller. It returns `instruction`, RGB uint8 arrays in `images` and `goal` keyed by wrist, left and right, and measured `proprio` in the organiser's base-frame convention. `render()` returns just the current views. `proprio()` reads state without rendering.
- `step(row)` accepts six commanded-target increments in radians and an absolute gripper opening. The simulator clamps increments to ±0.05 rad, applies joint limits and the pack's TCP/elbow speed scaling, and advances ten 5 ms physics steps. Subtract the pre-step commanded `target` from the post-step value to recover the applied joint increment. Each call accepts one action row. A controller using chunks should stop applying remaining rows when the result reports `done`.
- `teacher_scene()` exposes ground-truth body IDs and poses, target positions, dimensions, supports and applicable orientation requirements to the teacher. Team goal vectors and simulator body poses use world coordinates with the tabletop at z = 0. The palm position in controller proprioception is relative to the robot base, 0.187 m above the tabletop.
- `score()` returns `success`, `placed`, `total`, `progress`, `steps` and `done`. Team placements require the correct support contact, horizontal and vertical tolerances, rest, release, applicable orientation, clear decoys and six consecutive control steps. A later object placed too soon must leave its seat and re-enter in order. Geometric progress is mean fractional distance closed. Pack cases report the original engine's completion, counted placements and fraction placed. The evaluation horizon is 1,200 control steps.

## Handoff

TRANSFER-SIM belongs to the simulation/data owner. Input commit `476a232c03d9ea42b476e5c131cb2495ceb37437`. Changes are contained in this directory and `tests/test_transfer_world.py`. The participant-pack revision is `f864e36a1fd1d948222db176a43043a7e3b8db03`.

The native check passed all seven regression tests. The full bank passed 312 resets, 936 action-probe control steps, 276 staged team finishes, 12 anchor checks, and 1,872 JPEG checks on Mac CPU with MuJoCo 4.0.1. The scaffold check ran 166 tests with 21 optional skips under its separate Python environment. Teacher rollouts and trained-model results belong to their respective workstreams. See [coverage](evidence/coverage.json) and the [case manifest](evidence/manifest.jsonl).

An independent second full export reproduced the manifest byte for byte, including all state and JPEG hashes. Manifest SHA-256 is `866501f0066ab79774e5370924362451d8e43cc2027fe6d8bec95e1aee264b54`. The two runs took 50.3 and 48.0 seconds respectively on this Mac.
