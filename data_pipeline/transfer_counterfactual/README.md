# Matched goal choices in the transfer world

Three development colour-sort scenes each contain two coloured pieces and their matching bins. For each scene, one branch asks for the first piece, and one asks for the second. Both branches use the same unmodified native geometry, starting joints, object poses, lights and wrist/left/right cameras. The native world builds a separate goal-reference state with just the named piece moved to its bin. This capture changes language and visual goal together, so it cannot identify which modality a policy used.

On the pinned MuJoCo 4.0.1 macOS/CGL runtime, all six attempts succeeded, passed native contact, lift and release checks, and replayed with identical physical state hashes at every control step. Each chosen object reached its required support and remained there for six steps, clear of the decoy. The alternative object's measured final XY error exceeded its placement tolerance in each branch. All three current views, the complete public proprioception and the initial physical-state hash matched within each pair. Each of the three goal views changed.

| Development scene | Branch lengths in 20 Hz steps | Peak joint-target difference within the first 16 steps | Peak joint-target difference over the common trajectory |
|---|---:|---:|---:|
| 60300 | 264 / 260 | 0.0790 rad | 0.3750 rad |
| 60301 | 258 / 265 | 0.0529 rad | 0.3293 rad |
| 60302 | 256 / 254 | 0.0544 rad | 0.3314 rad |

The first applied commands match. Within the first 16-step chunk a single joint increment differs by up to 0.0064–0.0093 rad. The dataset contains 108 positive windows and exactly three matched sibling pairs at frame zero. This demonstrates action-relevant variation in the training data. It does not measure a learned policy's ability to use the goals.

The immutable student manifest is at `.local/transfer-counterfactual/v1/manifest.json`, SHA-256 `5834b18e44c5edf17224bb4ba767b53d0e8d133bd0ee9f6f37655ea866da34c8`. Student arrays contain six RGB views, measured joint positions and gripper opening, and the following sixteen applied action rows. Language is in each manifest row. The privileged trajectory sidecars and outcome metadata serve offline verification. Only the rows' listed window files supply model features.

Both branches keep the catalogue scene ID as their group, including when the same seed appears in ordinary colour-sort imitation. All 108 windows belong to training. Combined with expanded-v1, the native trainer loader read 2,310 windows (2,103 train, 207 validation). The combined audit found zero cross-split parent, scene-group or exact current-image/state collisions. The three development scenes provide no estimate of accuracy on new scenes or the final panel.

## Reproduce and verify

Use the repository's native simulator development environment, the same captured teacher/world source revisions, NumPy, Pillow and the organiser engine. The checked-in evidence records each source file's SHA-256, the engine bundle, package versions, all attempts and the combined audit. Rendered pixels may vary across graphics implementations.

```sh
python -m data_pipeline.transfer_counterfactual.collect \
  --engine-dir "$RC_ENGINE_DIR" --output .local/transfer-counterfactual/reproduction \
  --seeds 60300 60301 60302
python -m data_pipeline.transfer_counterfactual.verify .local/transfer-counterfactual/reproduction
RC_COUNTERFACTUAL_DATA="$PWD/.local/transfer-counterfactual/v1" \
  python -m unittest discover -s tests -p test_transfer_counterfactual.py -v
```

The collector accepts only colour-sort development seeds from the existing imitation bank. It exports windows only when both branches pass the physical checks and replay. A training fit can pass the immutable directory alongside expanded-v1 to `training.playground_fit.read_manifest` for its independent validation groups.
