# Does adding Isaac improve RGB part detection in MuJoCo?

**Decision. Keep the mixed detector out of the policy.** On 28 held-out native MuJoCo parents, both trained detectors found 118 of 121 visible part regions. Adding Isaac increased false positives from 1,434 to 1,671. The RGB histogram had the highest region F1 on each of the three cameras. The MuJoCo-only detector had the highest pooled foreground pixel IoU.

| Training data and detector | Region precision | Region recall | Region F1 | Side F1 | Wrist F1 | Pixel IoU | Matched median centroid error |
|---|---:|---:|---:|---:|---:|---:|---:|
| Native RGB histogram | 12.9% | 86.8% | 22.5% | 19.4% | 34.6% | 0.143 | 1.25 px |
| MuJoCo MLP | 7.6% | 97.5% | 14.1% | 15.3% | 12.1% | 0.189 | 0.80 px |
| MuJoCo + Isaac MLP | 6.6% | 97.5% | 12.4% | 12.7% | 11.8% | 0.156 | 0.67 px |

### Where the errors occurred

On the previously unseen team sphere and peg families, both trained detectors found all 48 visible regions. Isaac reduced false positives from 418 to 362, improving region F1 from 18.7% to 21.0%. On the public fastener tasks, both found 70 of 73, but false positives rose from 1,016 to 1,309. The mixed detector's three missed regions were all washers in side views. On the public fixture seed 64111, its left-camera output contained 85 proposals for three visible regions. It found all three. A grasp selector would still have to reject the other 82.

Across all parents, the mixed model's F1 difference was −1.75 percentage points. A paired bootstrap over 28 parents gave a 95% percentile interval of −2.66 to −0.66 points (4,000 resamples preserving all three views). This describes variation across the sampled scenes at one model initialisation. The centroid error covers matched regions only. It cannot establish that a controller could choose the correct grasp.

### Data and budget

- Input repository revision `e1a8f4799ea4d225b2c0d2431930363ab1ef77aa`. The native data generator uses the participant engine for the two public tasks and the team transfer-world geometry for the other families. Each parent contributes one reset pose at 640 × 360 from wrist, left and right.
- Training had 36 parents, comprising 24 across eight team development families and 12 public parents. Six of those parents had both warm and cool Isaac renders. The data builder checked image hashes, camera centres, rotations, vertical fields of view and the published native/Isaac intersection and union counts for every positive class in all 36 paired views.
- Testing had 16 fresh parents across two held-out team families and shapes (sphere capture and peg socket) and 12 new public seeds across two familiar tasks. Public seeds hold out poses, while the team split also holds out shapes. All 84 test images were native. The Isaac development images and the final MuJoCo families were excluded from fitting and scoring.
- The same parent, camera and repeat slots feed both learned arms. The six paired parents are deliberately oversampled in both arms. For the mixed arm alone, two out of three slots on these parents use warm or cool Isaac RGB and that variant's mask. Total sampled pixels per arm were 57,024, including 14,112 positives. The mixed arm used 36,288 native, 10,368 warm and 10,368 cool samples.
- Each MLP uses 39 RGB-derived features (intensities, neighbourhood averages expressed as contrast, and directional contrasts), hidden layers of 48 and 32, and one foreground logit. Both had the same initial weights, eight epochs, batch size 512, shuffle order, AdamW settings and 896 updates. The baseline estimates foreground probability in 4,096 RGB bins from the same native training pixels. All three use a fixed probability threshold of 0.5.
- Sampling emphasises foreground and nearby negatives during training. The deployment prevalence is much lower. The large number of false detections makes calibration on a separate development bank a testable next step. The frozen test was never used to tune the threshold.

### Target and scoring

The model receives one RGB image. Simulator masks select supervised training pixels and supply evaluation ground truth. Foreground merges Isaac IDs 6–13 (small bolt, large bolt, nut, washer, item0–item3). IDs 0–5 (background, table, pedestal, arm, gripper and fixture) are negative. Native rendering uses the same visible geom groups and positive body mapping. Pack clutter washers are positive under the upstream mapping. Team clutter is negative. This measures visible part-like regions and includes distractor hardware. It does not resolve which object the instruction requests.

The scorer separates ground-truth regions by class and 8-connectivity. It pools all predicted foreground into 8-connected regions. Both sides discard regions smaller than 12 pixels for detection metrics. Overlapping pairs match one to one, in descending mask IoU order, at IoU ≥ 0.25. Precision, recall and F1 pool counts. Foreground pixel IoU includes all pixels. A physical object can split into multiple visible regions, and touching parts of the same class can merge. All measurements use an initial static pose. Real imagery, novel camera poses, closed-loop success and action latency remain unmeasured.

### Reproduce and load

Run from the worktree root. Use the participant engine's native Python for rendering. The fit and score stages ran on Python 3.12.13 with torch 2.15.0, NumPy 2.5.5, SciPy 1.18.1 and Pillow 13.0.0. Set `RC_ENGINE_DIR` if the installed practice engine is outside its default location. The checkout includes the Isaac training PNGs. The following commands create fresh output directories.

```sh
work=$(mktemp -d)
engine_python="${RC_ENGINE_DIR:-$HOME/Downloads/reality-check-practice/engine}/.venv/bin/python"
uv venv --python 3.12 "$work/learner"
uv pip install --python "$work/learner/bin/python" torch==2.15.0 numpy==2.5.5 scipy==1.18.1 pillow==13.0.0
"$engine_python" -m training.sim_render_fit.data "$work/data"
"$work/learner/bin/python" -m training.sim_render_fit.fit "$work/data" "$work/weights"
"$work/learner/bin/python" -m training.sim_render_fit.score "$work/data" "$work/weights" "$work/score"
cmp "$work/score/frames.json" training/sim_render_fit/evidence/v1/frames.json
"$work/learner/bin/python" -m unittest discover -s tests -p test_sim_render_fit.py -v
```

The first native render took about 14 seconds. On an Apple M4 Pro CPU, feature generation and fitting took 1.22 seconds for MuJoCo and 1.48 seconds for the mixed arm. Loading and scoring all three detectors took 11.40 seconds. The learner used two PyTorch CPU threads. The existing Isaac assets were reused. A second end-to-end run reproduced the data manifest, learned checkpoint hashes and individual frame results. Renderer or library changes can change pixel hashes.

```python
from training.sim_render_fit.model import load_model, predict

detector = load_model("training/sim_render_fit/weights/v1/mixed.pt")
foreground = predict(detector, rgb)  # uint8 H × W × 3 -> boolean H × W
```

### Handoff

ML-02/sim-render-fit · learning owner · Codex · core · done. The local branch is `learning/sim-render-fit`. Owned paths are this directory and `tests/test_sim_render_fit.py`. No policy, dependency manifest or submission configuration changed. The three fitted files are local under `weights/v1/`, which the repository excludes from Git. A fresh checkout can regenerate them with the commands above.

- [Frozen splits, image hashes and engine revision](evidence/v1/manifest.json)
- [Training budget and checkpoint hashes](evidence/v1/training.json)
- [Per-camera, family and source metrics](evidence/v1/metrics.json)
- [Frame-level detections, misses and matched centroid errors](evidence/v1/frames.json)
- Local snapshots: [MuJoCo](weights/v1/native.pt), [MuJoCo + Isaac](weights/v1/mixed.pt), [histogram](weights/v1/rgb_histogram.npz)
