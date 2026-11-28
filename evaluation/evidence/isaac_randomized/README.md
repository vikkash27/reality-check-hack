# Eight randomized workcells on one Isaac Sim L40S

One GPU rendered eight independent tabletop scenes and all 24 calibrated cameras concurrently. The saved pilot contains **16 synchronized three-view observations** from eight reset poses, each captured under two appearances. At eight cells the renderer delivered **12.32 camera triplets/s**, compared with **11.51 at four cells**, a 7% gain. A triplet contains wrist, left and right RGB plus a semantic mask for each view. [Timing record](measurement.json) · [Dataset index](dataset/dataset.json)

![Isaac render pairs and semantic masks for a training bin and a validation peg socket](dataset/preview.jpg)

| Live cells | Camera products | Warm triplets/s | Cool triplets/s | Aggregate RGB/mask camera pairs/s | Sampled device memory |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 4 | 12 | 11.60 | 11.42 | 34.53 | 3,477 MiB |
| 8 | 24 | 12.17 | 12.48 | 36.96 | 5,525 MiB |

Each measurement covers six synchronous Replicator steps after five warm-up steps and includes reading RGB and semantic arrays. It excludes initial scene assembly, shader warm-up, PNG encoding and download. The board was an NVIDIA L40S with 46,068 MiB available. Isaac Kit startup took 46.5 s. The single sandbox took 183.0 s from creation request through termination, including retrieval. This trial measures batched rendering of static scenes. Isaac advanced no physical time. The 144 timed triplets include repeated measurements of each static pose. Sixteen unique scene/appearance triplets were saved. Billing was not queried. [Run and image identity](measurement.json)

## What each sample teaches

The six training parents cover bin drop, platform placement, rod alignment, wrong-bin recovery, size selection and the public bolt-and-nut fixture. Two peg-socket parents belong to the validation family. Variants of each parent share its split. No sealed final family was rendered. Catalog variation changes shapes, object and fixture poses, and camera placement across parents. Within each matched pair, the calibrated camera intrinsics/extrinsics and physical state are fixed. Table diffuse colour and roughness vary by seed and appearance. The two light settings also change key-light direction, colour and intensity and dome intensity. [Scene provenance and exported transforms](source-manifest.json)

Read `dataset.json` and load the paths in `record.views[role].paths.rgb` and `.class`, relative to the index. The PNG masks contain integer indices into `classes`. The two appearances of one parent provide a consistency target for a visual encoder. The mask provides separate supervised segmentation targets, including the native fasteners. The records include the instruction, reset proprioception, camera intrinsics via vertical field of view and image size, and camera-to-world transforms in the original workcell frame. `capture_id` identifies the synchronized render batch; `sample_id` identifies its individual cell. Camera order is wrist, left, right. [Dataset index](dataset/dataset.json)

All **48 RGB PNGs and 48 mask PNGs** passed shape, dtype and checksum checks. All 24 camera comparisons had identical masks across appearances. Per-camera RGB mean absolute differences ranged from **27.58 to 49.85** on the 0–255 scale. Against independently rendered MuJoCo masks, pooled intersection-over-union was 0.991 for team item0, 0.958 for item1, 0.999 for the M16 and 0.999 for the M30. Only one parent contains those two fasteners. The M30 was visible in its side views and absent from its reset wrist image. Manifest checks place every exported body, TCP and camera within `1e-8` of the corresponding MuJoCo transform at reset. The full comparison uses visible classes and excludes the unmodelled room. [Pixel checks](dataset/validation.json) · [Transform and input hashes](source-manifest.json)

This release supplies auxiliary perception data for FLUX experiments. It contains no goal photographs, expert actions, contact trajectories or training results. A policy-training run needs aligned action-labelled demonstrations. The 5.3 MB pilot is present in this directory, so inspection and training-side loading require no Modal account.

## Reproduction

The calibrated converter, RTX frame reader and bounded launcher are pinned to workcell commit `2a19ba927e8c7ebf0521869f85453c91cb60ab53`. The runner verifies SHA-256 before use. Geometry is regenerated from the local participant pack and transfer-world modules listed in the source manifest. The scene seeds and appearance parameters are reproducible. Cross-driver pixel identity has not been tested.

From repository root, use the practice-engine Python with MuJoCo, Pillow and OpenUSD 25.11 for preparation. Use the local Modal environment only for the explicitly billed GPU step. All output directories must be fresh.

```sh
export PYTHONPATH="$PWD"
base_dir="$(mktemp -d)"
base_commit=2a19ba927e8c7ebf0521869f85453c91cb60ab53
for filename in isaac_workcell.py isaac_workcell_prepare.py isaac_workcell_worker.py; do
  git show "$base_commit:infra/modal/$filename" > "$base_dir/$filename"
done
engine_python="$HOME/Downloads/reality-check-practice/engine/.venv/bin/python"
modal_python="$HOME/.local/pipx/venvs/modal/bin/python"
PYTHONPATH="$PWD:/tmp/rc-isaac-wc-usd/lib/python3.11/site-packages" "$engine_python" \
  -m infra.modal.isaac_randomized prepare --base "$base_dir" --pack /tmp/isaac-random-pack
"$modal_python" -m infra.modal.isaac_randomized run --base "$base_dir" --pack /tmp/isaac-random-pack \
  --out /tmp/isaac-random-run --accept-nvidia-license
"$engine_python" -m infra.modal.isaac_randomized_check /tmp/isaac-random-run/samples.zip /tmp/isaac-random-checked
"$engine_python" -m unittest discover -s tests -p test_isaac_randomized.py -v
```

The original sandbox used the pinned NVIDIA Isaac Sim container on one L40S with 6 requested CPUs, 32 GiB host memory and a 420-second hard timeout. [Worker](../../../infra/modal/isaac_randomized_worker.py) · [Preparation and launcher](../../../infra/modal/isaac_randomized.py) · [Data verifier](../../../infra/modal/isaac_randomized_check.py)
