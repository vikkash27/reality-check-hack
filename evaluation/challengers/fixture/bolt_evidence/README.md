# Smaller bolt insertion

The camera-only executor seated the M16 in the matching 20 mm bore in **6 of 8** previously unused public fixture starts. The same controller seated it in **7 of 8** when supplied with evaluator-only reference poses for the bolt on the table and the bore. The official per-part test requires tilt, lateral position and height within tolerance, release and rest.

| Seed | Camera score | Camera bolt seated | First seated step | Final goal distance | Reference score | Reference bolt seated |
|---:|---:|:---:|---:|---:|---:|:---:|
| 10100 | 7.50 | Yes | 396 | 0.50 mm | 7.50 | Yes |
| 10101 | 7.50 | Yes | 420 | 0.92 mm | 7.50 | Yes |
| 10102 | 7.50 | Yes | 672 | 0.23 mm | 7.50 | Yes |
| 10103 | 7.50 | Yes | 348 | 0.79 mm | 7.50 | Yes |
| 10104 | 7.50 | Yes | 684 | 0.18 mm | 7.50 | Yes |
| 10105 | 1.92 | No | — | 49.48 mm | 7.50 | Yes |
| 10106 | 7.50 | Yes | 354 | 0.66 mm | 7.50 | Yes |
| 10107 | 0.00 | No | — | 237.46 mm | 0.00 | No |

The native macOS MuJoCo 4.0.1 public simulator ran all 16 episodes to 1,200 steps. Each paired reset had the same initial physics hash. The isolated bolt executor leaves the nut on the table, so a seated bolt earns 7.5 partial points and the full two-part task remains incomplete. The terminal field `distance_m` is the 3-D distance from the bolt body origin to its seated reference position. No run triggered a decoy violation.

The controller finds the bolt and fixture in the current and goal cameras, pinches the smaller bolt near its head and checks the measured jaw opening on lift. It carries the bolt above the bore, turns it head-up, lowers its tip into the chamfer and opens the fingers. The gripper approaches the bore from the side to keep the elbow within its joint range. When the bolt starts leaning, the executor carries it away from the fixture, lays it on the free tabletop and reacquires it. The insertion stage uses a fixed tip-to-palm transform derived from development grasps. Seven of the eight camera episodes reached a planned retreat; one exhausted a descent waypoint. A completed motion sequence alone does not verify seating.

The 12 development seeds produced 10 settled bolts, including three initially leaning bolts. Those short diagnostic trials stopped after the executor ended and an additional settling period. They informed the controller and are separate from the eight full-length trials above. An additional wrist-voting variant failed to fix the two known development misses and was discarded.

Seed 10105 finished with the bolt displaced from its seat. Exact reference localisation recovered that case. Seed 10107 also failed with reference localisation, implicating the grasp or approach after the leaning-bolt regrasp. This eight-case diagnostic gives separate evidence for perception and manipulation failures. Competition-container and hidden-scene performance remain unverified.

[Public-camera results, hashes and phase timing](camera.json) · [Reference localisation results](reference.json) · [Development phase traces](development.json)

## Reproduction

Run with the official practice engine's Python environment, OpenCV and the team SDK. Place the pinned Kazy release in the expected local cache. The participant benchmark exports only the participant modules. The reference runner applies a test-only override in its own evaluator process.

```sh
python -m evaluation.challengers.fixture.benchmark \
  --skill smaller_bolt_to_hole --seeds 10100 10101 10102 10103 10104 10105 10106 10107 \
  --out /tmp/fixture-bolt-camera-repeat.json
python -m evaluation.challengers.fixture.bolt_evidence.reference_benchmark \
  /tmp/fixture-bolt-camera-repeat.json /tmp/fixture-bolt-reference-repeat.json
```
