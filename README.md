# rc-fastener-controller

Reality Check policy: a goal-conditioned pick-and-place controller for the printed fastener kit. It finds the fixture
and parts from the three camera views with classical image processing, then plans grasps, transfers, insertions and
tip-overs with the UR12e kinematics in `fastener_policy/geometry.py`.

- Entry point: `fastener_policy.controller:FastenerPolicy` (`manifest.json`, schema version 3).
- Weights: `cell.json`, `fixture.json` and `parts.json`, loaded from `RC_WEIGHTS_DIR` (`/weights`).
- Requires the packages in the judged image (numpy, scipy 1.18, opencv).
