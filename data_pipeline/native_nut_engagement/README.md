# Preserve a seated bolt and pocket the matching nut

This local evaluation uses the unmodified participant engine at `60b22ac`.
Each fixture has an M24 or M30 bolt, its compatible nut, and a second,
differently sized nut. Each case starts with all three parts loose. A shared
teacher physically picks up the bolt and inserts it head-up in the matching
round bore. The evaluated action starts after the bolt is released and
settled. The instruction asks for the matching nut in its separate hex pocket
while preserving the bolt and the other nut. The cases contain zero washers.

The native nut uses a convex collision hull that fills the bore. The bolt
shank has a smooth collider and the native stacked-part scorer accepts
bolt/washer pairs. It cannot measure screw-thread engagement, torque, or
rotation-dependent advance. The source references in the pinned engine are
`rc_engine/tasks/tabletop.py` lines 635–646 and 939–958, and
`rc_engine/assets/fasteners/VENDORED.md` lines 65–73. The independent
mesh, collision, and parser checks are recorded in
`.local/native-nut-engagement/asset-audit.json`. The suite's
`evidence.json` records its SHA-256.

## Measured local outcome

| Panel | Layouts | Bolt prelude prepared | Oracle passed | Hover passed | Wrong nut passed |
|---|---:|---:|---:|---:|---:|
| Scorer calibration, 31861000–31861002 | 3 | 2 | 2/2 | 0/2 | 0/2 |
| Held-out, 31861003–31861011 | 9 | 9 | 9/9 | 0/9 | 0/9 |

The 31861002 setup carried and released the bolt but never achieved its
native seat hold. That layout is recorded as a setup failure without a policy
score. Each of the three control runs on every prepared layout reproduced
the same full native handoff state hash before selecting its first nut action.
The hover control physically raised the requested nut and held it above the
fixture. The wrong-nut control physically lifted the distractor and attempted
its own pocket. The oracle used measured simulator poses. These counts measure
the local evaluator and three scripted controls. Learned checkpoint runs: zero.

The nine held-out oracle cases finished 295–326 control steps after handoff.
Both jaws held the nut at a measured 47.4–53.7 mm test lift. The largest bolt
movement after handoff was 0.0062 mm. The largest 5 ms force sample was
120.79 N, including the common prelude. Each pass required native released
rest and the ordered success hold, continuous previous-bolt goal satisfaction,
≤4 mm bolt and distractor displacement, and unviolated native safety limits.

## Reproduce the evaluation

Run from the repository root with the pinned engine interpreter. The output
directory must be new. The reference catalogues are read only for seed and
available state-hash exclusions. No prior held-out scene is instantiated.

```sh
RC_SAFETY_STOP=enforce \
RC_ENGINE_DIR=/Users/vikkash/.t3/projects/reality-check-hack/.local/contestant-pack/engine \
/Users/vikkash/Downloads/reality-check-practice/engine/.venv/bin/python \
  -m data_pipeline.native_nut_engagement.evaluate \
  --out .local/native-nut-engagement/reproduced \
  --frozen-index /Users/vikkash/.t3/projects/reality-check-hack/.local/scale-public/v1/index.json \
  --exclude \
  /Users/vikkash/.codex/worktrees/436e/reality-check-hack/.local/transfer-scorecard/suite.json \
  /Users/vikkash/.codex/worktrees/436e/reality-check-hack/.local/transfer-scorecard/confirmation-suite.json \
  /Users/vikkash/.codex/worktrees/255d/reality-check-hack/.local/moondream/panel-v4/dev/manifest.json \
  /Users/vikkash/.codex/worktrees/255d/reality-check-hack/.local/moondream/panel-v4/final/manifest.json

/Users/vikkash/Downloads/reality-check-practice/engine/.venv/bin/python \
  -m data_pipeline.native_nut_engagement.receipt \
  .local/native-nut-engagement/reproduced .local/native-nut-engagement/asset-audit.json
```

## Use a checkpoint from the prepared observation

Create the native environment with `environment(eng, seed)` and run
`samples, setup, prelude = prepare(eng, env, seed, render=True)`.
A failed `setup["prepared"]` ends the setup attempt. For each checkpoint,
reset and repeat the same prelude, verify the expected `handoff_hash`, then
obtain the handoff packet with
`eng.schema.encode_obs(env.spec, 0, observation(env), 90)`. It contains
the three current frames and three fixed finished-scene frames. The live
environment still holds the bolt in its verified seat. Set `env.render=True`
before taking candidate actions to obtain subsequent camera frames. The arm's
commanded target at handoff is `env.target`; preserve that state across the
boundary. The existing native simulation step limit includes the prelude.
Report candidate control steps relative to handoff and exclude setup actions
from the candidate's decisions. The stored raw native score includes setup
timing and is marked accordingly.

The verified suite is `.local/native-nut-engagement/cases-v1/`.
Each prepared seed directory contains `0-{wrist,left,right}.jpg` from
handoff and `goal-{wrist,left,right}.jpg` from the native scorer's goal
scene. The report records their hashes, instruction and proprioception hash.
The NPZ files store actual applied increments, absolute gripper apertures,
phase names and post-action native state hashes for diagnostic replay. The
evaluation creates zero training windows.
