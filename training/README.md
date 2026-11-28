# Learning workstream

**Human owner:** Teammate 2. **Agents:** ML-01, ML-02, ML-03.
See [roles](../docs/team/ROLES.md).

Implements the offline UR12e FLUX.3 Action backend (`policy/backends/flux.py`),
action-contract & train-only normalization (`training/ur12e_contract.py`),
custom-embodiment dataset plug (`training/ur12e_dataset_plug.py`),
atomic immutable snapshot exporter/verifier (`training/export_snapshot.py`),
and Modal GPU pilot specification (`training/modal_pilot.py`).

## Latest measured candidates

V1 is the first fitted UR12e projection served offline through the official runtime. It passed the real-weight model check and returned 16 valid actions. Its full seed-zero bolt rollout scored zero. The second output-head calibration improved label fit but lost to holding position on the three validation panels. The next experiment trains deeper adapters with visual goals, then checks whether the robot grasps and places more objects on paired seeds. [Offline package and gate](../infra/modal/evidence/flux-fit-v1/README.md) · [Rollouts](../evaluation/evidence/flux_playground/README.md) · [V2 ablations](evidence/playground-calibration-v2/README.md) · [Goal windows](evidence/goal_views.json)

## Verified upstream pins

| Component | Source | Pin | Notes |
|---|---|---|---|
| BFL standalone code | `black-forest-labs/flux-action` | `aea7863` | Apache-2.0, pure Python, custom embodiment dataset plug (`docs/embodiments.md`) |
| LeRobot in judged image | `huggingface/lerobot` | `v0.7.0` (`410c095eacc0011d998a73383eb94abed2715af0`) | Preinstalled in `rc-policy-v13` with `lerobot.policies.flux3` and `natten==0.21.7` (`flex-fna`) |
| FLUX.3 Action base weights | `black-forest-labs/flux-3-action-base` | `d540a6a8034004c43eb81758d2ca6ab645882126` | **Gated (`gated=auto`, `flux-kommunity-license`)** — human authorization required |
| Real dataset (DATA-01) | `w3joe/reality-check-dataset` | `39a058fa0a71ab0ae60dbdc14a83bab9e4964551` | 90 episodes, 22,410 rows; `action[t,:6] == state[t+1,:6]` (achieved next states, proxy increments only); 14 off-home rollouts; no goal columns |
| Judged runtime image | `ghcr.io/lucasucal/rc-policy:v13` | `sha256:35798e9e7beb1bad67e375b3b8b6ad4173672dd4bd72c33e182bfba9ea3850f4` | amd64, `torch==2.14.1`, `transformers==5.22.2`, `lerobot==0.7.0`, `natten==0.21.7` (`flex-fna`), no `flash_attn` |

## Shared UR12e action & embodiment invariants

1. **No foreign-embodiment substitution:** `FluxBackend` requires
   `embodiment == "ur12e_robotiq_2f140"`, `action_dim == 7`, `state_dim == 7`,
   `fps == 20`, `gripper_flip_dims == []`, and canonical competition views.
   SO-101 (6-dim, `side_by_side`, degrees) and DROID (8-dim, `action_prediction_droid`,
   flipped gripper) checkpoints are rejected at `load()`.
2. **No double-differencing:** When training/exporting pre-converted 7-channel event
   increments (`action_semantics == "event_increments"`), upstream FLUX must use
   `action_parameterization="absolute"` (`flux_action`) or
   `action_representation="absolute"` with `use_relative_actions=False` (`lerobot_flux3`).
   Both `training/ur12e_contract.py` and `policy/backends/flux.py` enforce this gate.
3. **Proxy provenance & off-home filtering:** Because `w3joe/reality-check-dataset`
   stores achieved next measured joints rather than historical controller targets,
   real-data differences are explicitly tagged `real_achieved_proxy_increments`.
   Off-home rollouts (14 of 90 episodes) are filtered out by default; normalization
   quantiles are fit on `split == "train"` only.
4. **No inferred gripper calibration:** Gripper calibration defaults to identity
   (`scale=1.0, offset=0.0`). Do not rescale by `1/0.8` from open maxima alone
   without physical/simulator calibration evidence.
5. **Offline immutable snapshots:** Every snapshot bundles `policy_config.json`,
   `export_manifest.json` (SHA-256 checksums), `model/`, and `encoders/`
   (`video_vae.safetensors` + `text_encoder/`) with zero Hub IDs and zero symlinks.

## Commands

```sh
# Local stdlib checks (includes FLUX backend, snapshot export, and UR12e contract tests)
make check PYTHON="uv run --python 3.12 python"

# Verify an exported UR12e FLUX snapshot offline
uv run --python 3.12 python -m training.export_snapshot verify --snapshot /abs/path/to/snapshot

# Check Modal GPU pilot prerequisites and blockers
uv run --python 3.12 python -m training.modal_pilot --check-only

# Core-owned actual-model contract gate (requires real local FLUX snapshot + torch/lerobot)
make model-check WEIGHTS=/abs/path/to/snapshot
```

## Real visual batch

The training plug reads `labels.npz`, `episode_manifest.json` and `audit_report.json` from DATA-01's output folder (`index_dir`). Set `source_root` to the matching pinned dataset with video shards. It selects contiguous train-only, usable labels and decodes 17 RGB frames at their source video timestamps for a horizon of 16. The baseline uses three current cameras. The archived example goal frames need visual review before use in a separate goal-conditioned experiment.

### Bounded single-window GPU experiment

Export one audited window with `python -m training.pilot_window --help` in the video environment. Its output includes the three RGB streams and train-only quantiles. From the repository root, use a Python environment with the Modal client to stage the gated base once and run the pilot:

```sh
python -m infra.modal.stage_flux --token-file /path/to/protected-token-file
python -m infra.modal.flux_pilot --upstream /path/to/flux-action --window /path/to/window.npz
```

The staging worker verifies each file against the pinned Hub revision on CPU. Only per-file download links reach the worker. The GPU run uses the official amd64 image, one RTX PRO 6000, offline local weights, a ten-minute timeout, and one transition from the 16-action source window. It trains the seven-channel output projection and records stage timings, memory and a reload test. The projection is an experimental overlay, and a deployable export requires the rest of the matching model configuration and components.

## Measured GPU pilot

The pinned 25.37 GB base snapshot loaded offline in 47.62 seconds. On one real three-camera transition the pilot updated the 21,504 weights of the UR12e output projection, saved and reloaded them, and returned seven finite action values. Peak GPU allocation across the run was 25.66 GB. The first encode took 17.57 seconds and inference immediately after reload took 0.148 seconds. This single warm inference excludes the policy server and transport. [Run report](../infra/modal/evidence/ur12e-20261128T132210Z-f05f3d1f/report.json) · [Launch and private volume location](../infra/modal/evidence/ur12e-20261128T132210Z-f05f3d1f/launch.json)

The first attempt exposed a v13 precision mismatch in VAE attention. The pilot keeps the RMS normalization calculation in FP32 and casts its query/key outputs back to the packed attention input dtype. The successful run used this adjustment in 46 layers. Apply the same precision handling when exporting this standalone model for serving.

## Remaining validation

- Multi-window training, held-out measurements and a complete offline policy export.
- End-to-end `make model-check` on a real exported UR12e checkpoint.
- Closed-loop simulator replay comparing `real_achieved_proxy_increments` against
  simulator-commanded trajectories.
