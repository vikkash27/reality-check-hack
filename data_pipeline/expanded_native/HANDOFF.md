# DATA-02 expanded demonstrations handoff

Simulation/data owner with Vikkash coordinating release. Core data collection
is complete for the 23:10 decision on 28 November 2026. Integration input
`f9b931eecc4407231d894b8780c8025e2bca1522`. All source changes belong to
`data_pipeline/expanded_native/` on `data/expanded-native-collection`.
Collection ran on the pinned participant bundle `60b22ac`, MuJoCo 4.0.1,
local macOS CGL and Modal Linux OSMesa CPU. The manifest pins the individual
shard source, runtime and archive identities.

## Learner release

`release-2310-v1` contains **2,508 windows from 85 accepted trajectories
across 52 independent scene groups**. The release audited 233 attempts.
It includes 43 verified instruction/goal contrasts across 24 matched scene
groups. Scene `21860401` completed four distinct instructions. All six
pairings differed in executed joint targets. The two washer placements
shared the same first 16 commands and then diverged at step 266.

The private Modal volume is `reality-check-flux3-pilot` in environment
`main`. The manifest SHA-256 is
`05e8c513441d92f2da646377d13f242e266bb0edda4d0c6075019f19b18a3afa`.

- Receipt at `datasets/expanded-native/v1/receipts/07cb9c7c4f9bf3dfd94033f715533c59c9c93f92d18c62c7b918356a960e50d4.json`.
- Training archive at `datasets/expanded-native/v1/releases/f3c7d9251687dfe7710e2fdee07b12c097774f97ebf697d63f1131bd58763bae.tar`.
- Ordered assembly diagnostic archive at `datasets/expanded-native/v1/diagnostics/cfab23b034783ac7050db355b67203df040539126f4d8e98bc31d7d7a4f87848.tar.gz`.

The archive's `train/` directory loads alongside an independent frozen
validation source. Both existing loaders read all 3,053 combined windows
in the smoke check, including 65 frozen validation windows. A fresh Modal
download matched the archive and manifest digests and passed the transfer
loader again.

## Coverage and verification

- Two on-edge nut demonstrations include bilateral lift, flat reorientation
  and release, then a second verified lift and native pocket placement.
- Three M24/M30 standing bolts reached the tray on their heads. Nine lying
  M16/M24 bolts completed matching bore insertion.
- Five M33-over-standing-M24 assemblies passed. Their final full windows
  cover release and the native hold. The washer-first ordered attempts
  yielded 0/14 and stayed in the diagnostic archive.
- Four interventions kept the fingers open for the first capture. The
  subsequent physical recovery supplied 111 windows beginning at the retry.
- Every admitted attempt replayed successfully, ended with the required
  native hold and met the physical admission checks. Maximum admitted 5 ms
  force was 149.964 N.
- The frozen 312 train/development episodes and both Moondream splits supplied
  seed and reset-fingerprint exclusions. Scorecard and confirmation supplied
  seed exclusions. The release identified zero overlap.
- Ruff, nine focussed regression tests and the pinned-pack `make check`
  passed. The scaffold ran 261 tests with 30 optional skips.

The release report records every object, posture and goal combination.
M33 washer work accounts for 48 of the 85 accepted trajectories.
Zero-positive combinations include thin M16/M20 washer tray placement,
leaning and standing bolt bore insertion, M30 bolt insertion, single-goal
flat M24 nut pocket placement in the three-part scene, and edge-on size
selection. The mixed seed band and two reserved goal combinations stay
outside this release.
Student performance and the 8/8 public release target remain with the
learning and evaluation owners.
