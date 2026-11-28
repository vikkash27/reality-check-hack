# Transfer teacher dataset

The privileged IK teacher completed 92 of 112 team-authored MuJoCo episodes on transfer-world revision `15104cb0ec82910c26eb61e9952ca5dcf8f18998`. The frozen `expanded-v1` dataset contains 2,202 FLUX windows. Each accepted episode passed the world's placement, release and six-step hold checks. Every required part touched a native gripper pad and rose at least 35 mm during observed pad contact. Replaying the original commands from a fresh reset reproduced the joint and object states, controls, targets and final success. These counts measure the teacher.

| Partition | Attempted | Accepted | Windows | Manipulated geometry |
|---|---:|---:|---:|---|
| Training | 96 | 81 | 1,995 | Block, brick, puck, rod |
| Diagnostic validation | 16 | 11 | 207 | Sphere, upright peg |

Eight training families cover bin placement, raised platforms, wrong-bin recovery, sorting by colour, ordered placement, selection by size, rod alignment and partially occluded retrieval. Validation covers sphere capture and peg insertion, with 8/8 and 3/8 accepted. The catalog assigns each family and object geometry to a single partition. Suffixes 00–11 supply development trials and 00–07 supply validation demonstrations. Suffixes 12–22 in development and 08–22 in validation remain available for prospective policy rollouts. The teacher never instantiates a final case or an anchored infeasible case.

## Inputs and targets

Each compressed window contains the measured seven-channel state at frame `t`, the next 16 applied actions, and six uint8 RGB views at 192 × 108. Current and goal cameras are ordered wrist, left, right. The instruction is in the window's manifest row. Episode-matched goal images come from a separate reference state. The expert uses object poses to plan and applies every movement through the world's action interface. Only the images, instruction and measured arm state enter the policy.

The full journal stores all commands, commanded targets, measured states, phases and replay hashes. It includes the terminal observed state. Each joint label is the change in the native commanded target across a step. Channel seven is the commanded absolute opening. The writer selects pre-action frames around transitions and motion midpoints and renders those frames during replay. Failed episodes retain their journals and contribute zero windows.

## Reproduce

Use the practice engine Python environment with the participant pack imported and the pinned transfer world present. The original run used MuJoCo 4.0.1 on an Apple Silicon Mac and three local CPU workers. Artifact roots below sit under the Git-ignored `.local` directory.

```sh
py="$HOME/Downloads/reality-check-practice/engine/.venv/bin/python"
out=.local/transfer-teacher/reproduction
"$py" -m data_pipeline.transfer_teacher.batch \
  --engine-dir .local/contestant-pack/engine --episodes "$out/episodes" --workers 3
"$py" -m data_pipeline.transfer_teacher.freeze \
  --episodes "$out/episodes" --out "$out/windows"
"$py" -m data_pipeline.transfer_teacher.verify \
  --episodes "$out/episodes" --dataset "$out/windows" --report "$out/verification.json"
"$py" -m unittest discover -s tests -p test_transfer_teacher.py
```

The batch resumes from complete journals. Freezing publishes a new directory, verifies source/runtime consistency and rejects split overlap. Verification checks every exported window against its trajectory and validates all six views. Compare the verification report's content digest for reproduced arrays. The manifest file also has its own digest for identifying the exact delivered run. JSON key order in physical audit entries may differ across worker processes.

The [frozen report](evidence/expanded-v1.json) records accepted and excluded seeds, action counts, source and engine digests. Captured 30,836 control steps across accepted trajectories. An independent capture of ordered-pair 60401 reproduced the trajectory digest and all 41 window digests. The integration audit counted 2,202 unique current-image/state combinations, with zero cross-split overlap. Each scene has one instruction and goal condition in this release.

## Local handoff

- `.local/transfer-teacher/expanded-v1/manifest.json` identifies the 133 MiB fit input. `training.playground_fit.read_manifest` loads it directly. The transfer-fit worker's reader accepts it as the second dataset following the legacy windows.
- `.local/transfer-teacher/final-episodes-v1/` holds the source journals.
- `.local/transfer-teacher/early-v1/` was the initial 71-window handoff. Its parents are included in the expanded release.
