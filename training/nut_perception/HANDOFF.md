# DEX-10/12 nut perception handoff

Keep the shipping participant in place. The FLUX readout chose the correct source and posture on 15 of 16 fresh requests, including all eight M36 requests. It placed 11 nuts. The RGB control and the trained readout with zeroed embeddings returned exactly the same action packets as FLUX on all 16 requests. The expensive encoder supplied no additional factual placements on this panel.

## Held-out paired results

| Participant or intervention | M24 source / posture¹ / placed | M36 source / posture¹ / placed | Factual action streams changed vs FLUX |
|---|---|---|---:|
| Shipping 7dc723c | 3 / 1 / 0 | 6 / 6 / 5 | 15 |
| Frozen execution, learner disabled, 5ee65e4 | 3 / 2 / 1 | 6 / 6 / 5 | 6 |
| RGB disappearance and drawing geometry | 7 / 5 / 5 | 8 / 7 / 6 | 0 |
| Same trained heads with all feature inputs zero | 7 / 6 / 5 | 8 / 2 / 6 | 0 |
| Native FLUX spatial maps | 7 / 7 / 5 | 8 / 8 / 6 | reference |

¹ Each count is out of eight. Posture requires both the correct source within 35 mm and the correct flat/on-edge class. It does not score continuous heading. FLUX mean scores were 57.224 for M24 and 65.271 for M36. Uniform choice over the available RGB proposals gives 2.17 and 2.50 expected correct sources. The training-mean position conditioned on requested size identified 0 and 3. Initial joint position and gripper state were constant across the panel. Held-out validation source/posture counts were 8/6 for M24 and 7/6 for M36.

**The learned path responded to the goal image.** Replacing just its native right-goal map with the other nut's goal preserved every factual classical input, including proposals, requested size and destination verification. It switched the selected source to the other nut on all 15 accepted requests, changed 15 action streams and placed 0/16. Switching only the learned size head changed 0/16 action streams. Whole-packet instruction-only and goal-only swaps each produced 16 abstentions. Switching both coherently selects the opposite member of each matched pair.

The zeroed head ties all proposals. The frozen inventory emits changed components first, so taking the first proposal already selected all 15 identifiable factual sources. The FLUX head's factual posture prediction improved from 8 to 15 correct over this zero-feature control. Before any edge push or grasp the unchanged wrist stage replaces the initial posture with a local fit or abstains. This explains why the posture improvement did not change factual actions. One M24 request failed the destination gate, three requests failed wrist refinement, and one M24 skill finished its motion without meeting the physical scoring predicate.

## Dataset and runtime

- Learning lane, core owner Teammate 2. Input main was 225573aac754b22c1599f14c058476318b469085. Ownership is limited to this directory. The layout and model protocol was pushed at e943e01, primary scoring and execution at 7088410, and isolated learned-branch swap diagnostics at 7db9178 before head fitting.
- The current pack is 60b22acaa2deda6b93b18d8af04e178f62a7c561. The 24/8/8 train/validation/test parents use distinct continuously sampled layouts in four rooms with M24, M36 and a nut or washer decoy. Both requests reuse the exact physical state, current images and proprioception of each parent. Each test size has six settled flat and two on-edge starts. Four of the 16 requested nuts had fewer than ten visible wrist pixels at reset. All had visible right-camera pixels. This panel tests the configured spawn region.
- The organiser supplied only observation RGB, goals, instructions and proprioception to the policy. Offline labeling used settled part centres, normals and segmentation. The readout sampled five locations in the current and goal right-camera grids, then learned separate source and posture ridge regressions for the requested size from training parents. Geometry supplied proposals, heading and destination. A fresh wrist check controlled execution.
- FLUX.3 Action base d540a6a8034004c43eb81758d2ca6ab645882126, native implementation aea7863fbbbda1e282fa7bde2054e290bf09b3f8. Only the pretrained KinoVAE ran. Its normalized 96-channel spatial output retained the 12×20 patch locations. The action denoiser, pooled action features and text encoder were unused. Size conditioning came from the participant instruction parser.
- Private volume `reality-check-flux3-pilot`, prefix `runs/nut-perception-51fadd85ea2c/`. The 22 MB `dataset.tar` has SHA-256 `8877e3db48fb3c0572a986bac0d03198663b93b0ef36bf4e853d8562d22d0c7f`. It contains all six wire JPEGs per request, parent manifests and scorer labels. The `maps/` directory holds 120 distinct native outputs indexed by RGB JPEG SHA-256. The fitted `head.npz` has SHA-256 `3f798c951ff43d8cb5537356675f299df76ca8cbfbbcecea52a0baf10229c0be`. The volume copy of the head was read back and verified. Raw episode records, source scores and logs are in `measurement.tar` with SHA-256 `54e322761aec9102d5b859134a36ef02e4724d80166c945fe0ca9e48e1405c70` under the same prefix.
- One NVIDIA RTX PRO 6000 Blackwell Server Edition sandbox, `sb-cOvfZ1wXfCDnviVvf1cwRn`, produced all maps. Modal reported 43.9997 GPU seconds, 46.3509 allocated seconds and 351.7108 queued seconds. Peak PyTorch allocation was 48.41 GiB with four images per batch. Estimated GPU cost was $0.0370 and total sandbox compute $0.0499 at the team's recorded rates. All remaining evaluation and fitting ran locally.
- MuJoCo 4.0.1, OpenCV 4.13.0, macOS ARM64, enforced current-pack safety. All 176 physical episodes verified reset identity, kept decoys clear, and recorded zero target clamps, joint step clamps, speed scaling or protective stops. Peak measured force, momentum and power across all arms were 68.80 N, 3.97 kg·m/s and 22.13 W. Maximum factual FLUX in-process act time per episode was 0.1224 s using cached native maps. This excludes online encoding, HTTP and server startup.

## Reproduction

Retrieve the immutable private artifacts into an empty directory. The original local run used the pack engine Python, OpenCV, the scaffold root and rc_sdk on PYTHONPATH, RC_ENGINE_DIR pointing at the current pack engine, and RC_WEIGHTS_DIR pointing at the five-file calibration snapshot with tree digest 85e21066286a3c1c6a48f8fffec07c144d89fa162c1d1a4134a7e614fefb2a77. Use the overlay export first on the participant module path. The shipping run requires a fresh interpreter with its own export there.

```sh
set -eu
run=$(mktemp -d)
prefix=runs/nut-perception-51fadd85ea2c
vol=reality-check-flux3-pilot
modal volume get "$vol" "$prefix/dataset.tar" "$run/dataset.tar"
tar -xf "$run/dataset.tar" -C "$run"
modal volume get "$vol" "$prefix/maps" "$run/maps"
modal volume get "$vol" "$prefix/head.npz" "$run/head.npz"
mkdir "$run/overlay" "$run/shipping"
git archive 5ee65e40d5bf6f3ab16800a587aed3b52e8e7fed | tar -x -C "$run/overlay"
git archive 7dc723c6ce81fac35d72a179f6be42bc5663d0c3 | tar -x -C "$run/shipping"
base_path=".:rc_sdk:${PYTHONPATH:-}"
export PYTHONPATH="$run/overlay:$base_path"
mod=training.nut_perception
python -m "$mod.score" train "$run/dataset" --maps "$run/maps" --head "$run/refit.npz"
python -m "$mod.score" score "$run/dataset" --maps "$run/maps" --head "$run/head.npz" --split test --mode flux --output "$run/source-test.json"
for arm in flux zero rgb disabled; do
    python -m "$mod.rollout" "$run/dataset" "$run/overlay" "$arm" "$run/$arm.jsonl" --maps "$run/maps" --head "$run/head.npz"
done
for swap in goal instruction native_goal native_instruction; do
    python -m "$mod.rollout" "$run/dataset" "$run/overlay" flux "$run/flux-$swap.jsonl" --maps "$run/maps" --head "$run/head.npz" --swap "$swap"
done
PYTHONPATH="$run/shipping:$base_path" python -m "$mod.rollout" "$run/dataset" "$run/shipping" shipping "$run/shipping.jsonl"
python -m unittest "$mod.test_readout" -v
make check PYTHON=python
```

For an independent data rebuild, run `python -m training.nut_perception.scenes NEW_ROOT SPLIT` for train, val and test. The extraction launcher accepts that root, a pinned native source directory and a new output directory. The participant compiled for research would use `training.nut_perception.participant:NutPerceptionPolicy` atop the exact overlay participant, with its calibration and `head.npz` under `/weights`, and the base inventory and verified video VAE under `/weights/d540a6a8034004c43eb81758d2ca6ab645882126/`. The research loader encodes new observation JPEGs online. The physical study replayed native outputs keyed solely by input JPEG content. The full online participant has no official load/act qualification or HTTP timing. No release branch, submission or deployment was made.

Four focused tests passed. The scaffold check passed 270 tests with 13 skips in the engine environment. Dependency changes are confined to the research-time requirement for the already-staged native FLUX source/snapshot. Stop this readout as a release challenger. The three wrist-refinement failures and the unseated M24 case remain available to the grasp and recovery owners in the paired evidence.
