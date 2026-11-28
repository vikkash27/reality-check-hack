# Flat M24 pickups on mixed training layouts

On eight new stock layouts, both pinned release policies found the correct M24 on four attempts, within 3.91–7.07 mm of its settled centre. All four nuts were flat and both policies classified all four as on-edge. Neither release achieved a bilateral M24 pinch. The DEX-11 RGB teacher classified those four as lying and placed three. It also placed the M24 on three layouts where the releases could not resolve the source. These six parents are the first training examples to inspect. The comparison checked initial physics, instructions and all six wire JPEGs on each request. [Matched native trials and action audit](nut_decision_comparison-v1.json)

| Training panel | Parents attempted | M24 placements / windows | M36 placements / windows | Replayed native steps |
|---|---:|---:|---:|---:|
| Stock M24 and M36 | 8 | 6 / 172 | 7 / 207 | 6,757 |
| Project Sim M24 and stock M36 | 8 | 2 / 60 | 4 / 116 | 13,456 |

Both banks used a third washer or nut, varying initial XY and yaw, the four public rooms and matching native hex seats. The M24 derivative keeps native grey material and friction and uses its measured exterior chamfer and across-flats dimensions. The native nut convex collider fills the bore. These labels cover external grasps and pocket placement. [Asset geometry](../projectsim_curriculum/README.md) · [Passive fit](seat-fit-v1.json)

**Morphology diagnostic.** Swapping stock, shallow and deep M24 geometry on the same eight training layouts produced 6/8, 1/8 and 4/8 teacher placements. Six shallow trials stopped at goal-pocket confirmation. The shallow placement on 11963905 scored 90.55. Crossover trials were diagnostic and contributed zero windows. The supervised morphology bank includes deep M24 targets on 11963901 and 11963905. Its stock M36 targets include both shallow and deep M24 distractors. [Stock contact traces](nut_decision_stock-v1.json) · [Morphology contact traces](nut_decision_chamfers-v1.json)

## Acceptance and split

Each admitted episode passed the original native score, six consecutive released seat-hold steps, clear distractors and enforced protective stops. Replay regenerated each applied action, state and post-step physics hash and checked the public JPEG bytes for every exported frame. At each 20 Hz sample in the recorded lift and transfer stages, both named pad colliders exerted greater than 0.0001 N normal force on the requested nut. Every transfer sample exceeded 35 mm above the settled start. This gate measures control-boundary contact. No teacher rollout triggered a stop, joint clamp, joint-target limit or TCP/elbow speed clamp. The two banks contain 555 windows from 19 episodes across 13 contributing parent layouts. Six parents supplied a pair of different goal/instruction combinations with different applied actions from identical initial public inputs. A second teacher execution and replay for stock parent 11963824 and deep-chamfer parent 11963901 reproduced all four native journals, all four pad traces and all 118 exported windows byte for byte.

Both panels were frozen before collection. The first checked 807 prior seeds and 440 state hashes. The second checked 815 seeds and 448 state hashes including the stock panel. The two training panels are disjoint. Neither intersects the predeclared exclusion index by seed or reset hash. A separate readback found no matching current RGB/state input among the 70 and 965 archived nontraining inputs in the original windows and pilot100 banks, respectively. All new labels are train-only. A learner fit and independent post-fit evaluation remain open.

## Reproduction

Run from the repository root with the current participant pack, the archived teacher sources, calibration and an environment containing the pack's MuJoCo, OpenCV, NumPy and Pillow. macOS needs headless CoreGraphics access for native rendering. The two frozen source Git objects may reside in the read-only T3 clone. The 288 MiB replay archive contains both frozen panels, all 32 native journals and pad traces, original JPEGs and scores. Its SHA-256 is `0687e42587da32edadbd9f8bfa6f899bf8f683bf83607d1b1404b69dea205a36`. It is stored in the private volume `reality-check-flux3-pilot` at `/isaac-fasteners/20261128T2227/evidence/nut-replay-v1.tar.gz`. The local root of this run was `.local/isaac-fasteners/flat-nut-decision-v1`.

Set `SHARED` to the T3 project's `.local` directory, `RELEASES` to the prepared paired release bundle, `PY` to its native practice Python, `REPLAY_ARCHIVE` to the evidence tarball and `OUT` to a fresh output directory. Use each exact frozen `panel.json` from the evidence bundle when reproducing the published bank. Fresh layouts need their own exclusion scan and output directory.

```sh
export RC_ENGINE_DIR="$SHARED/contestant-pack/engine"
export RC_WEIGHTS_DIR="$RELEASES/weights"
export RC_NUT_ASSETS="$SHARED/projectsim-curriculum/dex17-v1/assets"
export GIT_ALTERNATE_OBJECT_DIRECTORIES="$SHARED/../.git/objects"
export PYTHONPATH=.:rc_sdk OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
MOD=data_pipeline.isaac_fasteners
mkdir -p "$OUT/extern/participant" "$OUT/chamfers"
tar -xzf "$REPLAY_ARCHIVE" -C "$OUT" panel.json chamfers/panel.json
git archive 70884103f7517f3aaa7dffef7d4887ca408d4c04 training/nut_perception | tar -xf - -C "$OUT/extern"
git archive 5ee65e40d5bf6f3ab16800a587aed3b52e8e7fed | tar -xf - -C "$OUT/extern/participant"
ln -s ../extern "$OUT/chamfers/extern"
for bank in "$OUT" "$OUT/chamfers"; do
  "$PY" -m "$MOD.nut_decision" collect "$bank"
  "$PY" -m "$MOD.nut_decision" replay "$bank"
  "$PY" -m "$MOD.nut_decision_compare" "$bank" "$RELEASES"
done
"$PY" -m "$MOD.nut_decision_crossover" "$OUT/chamfers"
"$PY" -m "$MOD.nut_decision_audit" "$OUT" "$SHARED" "$OUT/audit.json"
```

The window manifests identify individual journal and NPZ checksums. Episode sidecars accompany the full-resolution JPEGs, requested/applied trajectory NPZ and pad trace in `episodes/<seed>/<requested-size>/`. The data package and comparison record are linked in the [23:10 handoff](DECISION_2310.md).

Task DATA-flat-nut-decision belongs to the core simulation/data lane. Input was `14a9bc0` on `data/isaac-fasteners` above `origin/main@f9b931e`. Owned source and evidence are `nut_decision*`. The local ARM64 CPU used up to three workers per job, with no Modal GPU or paid generation in this workstream. The comparisons used the stock `60b22ac` pack, baseline `7dc723c`, candidate `c11228a` and `ab823f4` calibration. All 32 baseline/candidate pairs had identical applied command hashes. The separate Isaac rendering and contact jobs have their own resource receipts.
