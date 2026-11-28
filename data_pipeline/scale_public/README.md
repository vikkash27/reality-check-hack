# DEX-11 scaled stock demonstrations

**Collection stopped at the owner’s request.** The fit release contains 300 training parents (101 bolts, 99 washers and 100 fixtures) and 12 development parents. Use `71cd7d2ebd87ca251868572531126a94360fcae76ddce4dae35bb20819a76077`. All six DEX-11 Modal apps stopped, and the shared collection directory rejects new dispatches. The commands below document the original run. Surplus artifacts are retained separately.

The immutable private Modal volume is `reality-check-flux3-pilot`, environment `main`. The shared collection directory on the team Mac is `~/.t3/projects/reality-check-hack/.local/scale-public/v1`. Files under `milestones/` identify exact 100-, 300- and 1,000-reset training releases as they become available. Each release is cumulative. The 12 development successes are additional independent layouts. The stock curriculum owns the 32 sealed promotion seeds.

## Training reader

Use Python 3.11+ with NumPy and Pillow, the Modal CLI authenticated to the private volume, and `zstd` on PATH. The index digest works without the collection directory. The reader downloads and verifies one compressed shard at a time. For Modal training on a mounted copy of this volume, set `SCALE_VOLUME_MOUNT` to its mount path to read the same verified bytes directly. Passing a milestone digest limits training to the named prefix. Each public input includes the instruction, three current views, three goal views, the observed six joints and gripper, and the public frame number. Frame order is wrist, left and right. Training labels are the next 16 commanded-target increments with the absolute gripper in channel seven. A recording includes the full wire JPEG for every teacher call, the full float64 requested/applied command arrays and the post-step physics hashes.

```sh
python -m data_pipeline.scale_public.load INDEX_SHA --split train --per-episode 1
```

```python
from data_pipeline.scale_public.load import windows

for row, sample in windows(index_sha, split="train"):
    instruction = row["instruction"]
    state, action = sample["state"], sample["action"]
    wrist, goal_wrist = sample["images.wrist"], sample["images.goal_wrist"]
```

Rollout length and the frequency of teacher calls vary. Supply `per_episode` to subsample a fixed number of uniformly spaced eligible calls per parent. Pass `split="validation"` for development. Keep seed, split, subtype, policy attribution, phase, outcome and reset geometry offline.

## Learning when to retry

The independent critique index at `critique-index.json` contains paired public observations before and after teacher decisions. Its immutable private index lives at `datasets/scale-public/v1/critique/indexes/SHA.json`. Both outcomes are retained under the same parent partition. The student can consume each pair's two RGB/proprio samples, goal, instruction and its own issued command history. Actual simulator-applied commands, preceding intention, branch choice, eventual success, score, safety and decoy outcome are supervision. A terminal score labels the later episode outcome. It does not establish that a particular branch caused that outcome.

```python
from data_pipeline.scale_public.critique import pairs

for observations, labels in pairs(critique_index_sha, split="train"):
    before, after = observations["before"], observations["after"]
    history = observations["command_history"]
    applied = labels["applied_history"]
    decision, eventual_success = labels["branch_choice"], labels["outcome"]["success"]
```

The matched cohort uses 12 extra training parents per family, a clean arm and a disturbed arm. Tray miss conditions also compare the opposite retry/continue branch where the controller reaches that decision. Conditions include forced first-grasp opening, the same miss with an obscured right camera, a brief opening during transport, and a small yaw bias around release. The first-grasp and covered-camera mechanism follows the DEX-10 grasp-outcome rollout at `6205106`. Each record stores applied commands, the exact changed ticks, covered frames and whether a branch could be overridden. Some episodes never reach an intervention. Tray centre distance to the inner edge is retained for offline review. Stage and geometry measurements do not enter inference. Matched arms contribute zero to the 1,000-reset count.

## Collection and acceptance

The independent seed schedule, translations and room rotation are in `protocol.py`. From ordinal 32, every eighth native draw per family reserves difficult public starts. Their pre-physics pose/position selection is reproducible using `hard_panel.py`: leaning or standing tray bolts, washers in outer spawn corners, or the fixture's leaning small bolt and on-edge nut together. A settled part can tip during reset. The ledger records its measured posture. Each family runs until it supplies its quota of accepted starts. A low-success posture can consequently be underrepresented in successful trajectories. Report both attempted and successful counts.

The accepted data reuse the stock record/replay implementation at `03d8ec5`, the grey-kit controller at `7dc723c` and the bolt reacquisition export at `c0e6445`. Calibration comes from Kazybek/dexterous-visionik-v1 revision `ab823f4`. The pack is `60b22ac`. Force safety is enforced. Recording stops at terminal success, protective stop or 1,200 steps. Admission requires terminal success and decoy clearance, then a fresh same-platform reset that reproduces the initial hash, every measured state, every applied action, every post-step physics hash and the terminal score. macOS uses native rendering and Linux workers use CPU Mesa. Renderer parity across platforms has not been assumed.

Run `collect` and `publish` with one instance per collection directory. The publisher writes content-addressed archives and read-verifies the private bytes before replacing the index or pruning owned pending files. Cloud leases carry independent attempt receipts. `readback --follow` streams the first, middle and final complete example of every remote episode through the same model-input validation used in training. `audit --final` checks the family quotas, prior panel exclusions, exact ledger membership and complete readback coverage.

```sh
python -m data_pipeline.scale_public.collect "$SCALE_ROOT" --workers 4
python -m data_pipeline.scale_public.publish "$SCALE_ROOT"
python -m data_pipeline.scale_public.readback "$SCALE_ROOT" --follow
python -m data_pipeline.scale_public.audit "$SCALE_ROOT" --final --out "$SCALE_ROOT/final-audit.json"
```

Use the engine environment for capture, replay and audit and the Modal environment for publication. On the team Mac, `source "$SCALE_ROOT/env.sh"` from this worktree sets the stock archive, clean teacher checkout, pinned weight directory, current engine, participant SDK, OpenCV, one BLAS thread and enforced safety. Cloud CPU resources are explicitly leased. Large artifacts and source weights stay outside Git.
