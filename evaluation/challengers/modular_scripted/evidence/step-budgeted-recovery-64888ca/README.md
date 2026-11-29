# Held-out and public replay of the recovery controller

Controller `64888ca4ed66e0ca50996139c10c0ba5b71f1687` used main-seg epoch 11 and pose-v1 epoch 36. The exact offline ARM64 capsule passed all ten organiser checks. The focused controller suite passed 75 tests. All 28 resets matched the previous controller, including the initial simulator state and all six RGB images.

| Local panel | Success | Protective stops | Peak TCP force | Mean cumulative `/act` |
|---|---:|---:|---:|---:|
| Public | 6/8 | 0 | 87.83 N | 2.74 s |
| Held-out | 0/20 | 0 | 81.60 N | 39.41 s |

The earlier `840d303` completed 6/8 public and 0/20 team-authored held-out cases. It recorded 19 held-out policy errors and one descent force stop. The baseline `7536371` with HF revision `3aa6a60` completed 0/20 on the same held-out resets. The separate 84-episode result for `840d303` is in the [previous comparison](../bounded-e11-pose36-20261129/paired84-summary.json).

## Placement and force

The controller now retains the active grasp, backs off 3 cm after losing alignment evidence, and tries the same placement again. If the wrist view is occluded during a retry, the two calibrated side views must agree before the controller uses them. An unresolved approach can use a previous reachable estimate to move to a standoff and re-observe before contact.

All 20 held-out episodes reached the 1,200-step cap with zero policy errors and zero action-budget timeouts. Nineteen retried final alignment. The washer-on-bolt case continued searching for a reachable target. Of the 15 cases that had lost visual evidence during final alignment in `840d303`, 15 made repeated alignment attempts and 15 reached the simulator's 1,200-step limit.

The M36 nut-to-tray and M24 bolt-to-hole case formerly stopped at step 137 with 171.83 N. In this build it reached step 1200 with 2.74 N peak TCP force. The trace recorded 10 recovery attempts while the controller was carrying and a terminal outcome of `step_limit`.

The [case results](case-results.csv) include all 28 tasks and seeds, per-case timing, force, speed, motion, repeated alignments, terminal cause and raw result hashes. The [priority-case traces](priority-case-traces.json) record recovery phases and guarded descent progress. The [run summary](results.json) records the revisions and panel totals.

The build falls short of the required one held-out success. Across the 28 cases, zero episodes exceeded 120 N TCP force or 0.45 m/s flange speed. The combined peak TCP force was 87.83 N.

## Reproduction details

The fixed benchmark used 1,200 simulator steps, a 90-second cumulative action deadline and enforced safety stops. The candidate received instruction, proprioception and three current and three goal RGB views. The benchmark ran locally with two native macOS ARM64 simulation workers and CPU ONNX inference.

The frozen gate plan had SHA-256 `b0dc9c1497a830f0b203fd669ce2a72e18a182c15ee99f398c05368fdc82f5b9`. The capsule receipt had SHA-256 `bcaf78fd6f713eae3b6beac0a42ecfdcc4b6b4c51555bb2318e12cd97f84ad27`. The offline selftest used `ghcr.io/lucasucal/rc-policy@sha256:44c732f59be0be553e9ed6a1b2094f01d6065a0394280f4b6038f02816a40375`.
