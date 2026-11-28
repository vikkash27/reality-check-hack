# Uploaded participant pack: changes to the research plan

Recorded 28 November 2026. This uploaded ZIP is the authoritative source for the scaffold. Archive identity and reference hashes are in `configs/participant_pack.json`.

| Item | Evidence | Required action |
|---|---|---|
| Provenance | `PUBLISHED_FROM=f864e36a1fd1d948222db176a43043a7e3b8db03` | Preserve this separately from the public mirror revision; it is organiser-source provenance. |
| Real dataset | Pack README/RULES identify `w3joe/reality-check-dataset`, `v3.0`, 93 episodes | Replaces the earlier missing-dataset assumption. Resolve the tag and audit downloaded data. |
| Data quality | Human demonstrations plus policy rollouts | Inspect success/quality labels; do not imitate every episode blindly. |
| Dataset actions | Next absolute joint targets and gripper command | Validate conversion to event increments jointly with learning. |
| Dataset state | Six measured arm joints and gripper opening | Raw JSON palm fields use an older convention; LeRobot omits them. |
| Real goal images | Not established by the pack description | Inspect metadata. Use verified successful final images or paired simulator goals. |
| Runtime | `rc-policy-v13`, recorded image digests unchanged | Preserve the runtime manifest. Judging installs no repository dependencies. |
| Request budget | Pack says 90 s; earlier supplied dashboard showed 60 s | Local practice defaults to 60 s pending enforcement evidence. |
| Source limits | 200 MB, 2,000 files, 20 MB/file; archives/native binaries rejected | Keep ZIP, weights and datasets outside tracked source. |

Sources: [rules](competition/contestants/RULES.md), [API](competition/docs/api.md), [submission](competition/contestants/SUBMIT.md).

## Verification boundary

The unchanged organiser self-test was run first. Its contract checks passed, but its example's load/act were skipped because torch/safetensors were absent here. The team scaffold adds an explicit standard-library hold backend so load/act and HTTP boundaries can be exercised locally. A passing hold check does not validate FLUX, physics, GPU throughput or leaderboard performance.

The simulator is imported locally, not committed. Copied documentation is an exact reference snapshot; links into engine assets resolve in the original imported pack.

## Setup review update

The shared repository already exists at https://github.com/vikkash27/reality-check-hack. Integrate on a branch and preserve existing work; this environment could not authenticate to inspect the remote. Devin is reserved for lightweight QA, while core Codex/Cursor/Antigravity agents implement and operate training/GPU work. A separate model-check gate rejects hold configurations.
