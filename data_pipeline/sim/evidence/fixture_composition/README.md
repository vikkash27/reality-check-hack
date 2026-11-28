# DEX-6 two-placement fixture references

Both placements and the six-step success hold have been reproduced in the official public `bolt_and_nut_to_fixture` native engine. The generator uses privileged simulator poses to plan; all motion is executed with the authorised six joint increments and absolute gripper command. The simulator, scoring rules, targets, contacts and task manifest are unmodified. The second teacher initialises from the live commanded target at handoff. Neither teacher is an entrant policy.

| Case | Bolt then nut | Nut then bolt |
|---|---:|---:|
| 10000, development | 75.344 / 828 steps | 75.363 / 727 steps |
| 10101, composition holdout | 77.723 / 860 steps | 74.914 / 755 steps |
| 10103, composition holdout | 79.706 / 866 steps | 79.525 / 769 steps |

The predeclared holdout was **10100 through 10105**, with both orders on every seed. Each order completed 2/6. At 10100 and 10105 the nut was outside the teacher’s flat-start condition. At 10102 the bolt failed the lying-start condition; at 10104 both conditions failed. Unsupported starts stop early. Their saved scores describe progress at that stop. All six completions across development and holdout matched every integration-state hash on replay in a fresh engine. In each, both parts were released, at rest in the correct seats, all decoys clear, and six consecutive fully met steps were scored. Nut-first saved 97–105 steps on the two successful holdouts but scored lower on precision. [Development outcomes](development/results.json) · [Holdout outcomes, including stopped cases](holdout/results.json)

## Reference for public-observation workers

On development seed 10000 in nut-first order, nut release began at step 296. The scorer accepted the nut at step 322. Handoff after retreat occurred at 339. The bolt closed at 435, lifted at 459, rotated head-up at 531, reached the standoff phase at 644, began final alignment at 703 and opened at 716. The bolt first met its goal at 722. The engine ended the episode at step 727. In bolt-first order the first goal was met at 412, handoff occurred at 465 and the nut first met its goal at 823. Both orders used zero joint increment clamps and zero TCP/elbow speed scaling. The timing and world-frame waypoint values are for this specific physical reference. [Nut-first phase and action trace](development/10000-nut-bolt-phases.json) · [Bolt-first phase and action trace](development/10000-bolt-nut-phases.json)

A separate rendered replay of the 727-step development trajectory captured **122 timestamp-aligned observations per camera**, the three fixed goal photos, measured proprioception, and the exact next action chunk for each observation. All 727 physics hashes matched again with rendering on. The JSONL rows contain public inputs with image paths plus supervised action labels. World coordinates and teacher phase names stay in separate diagnostic files. [Public capture verification](development/public-capture.json)

## Reproduce

The measured bolt teacher is pinned at commit `e5f3867d500e9859410da795d28ba813bff5071d`; later iterations can change behaviour. The source and engine IDs are in both reports. The generator takes a fresh destination. The render tool reads a checked-in JSON reference and creates a local directory with the camera files.

```sh
git show e5f3867d500e9859410da795d28ba813bff5071d:data_pipeline/sim/fixture_bolt_teacher.py > /tmp/rc-pinned-fixture-bolt.py
RC_PY="$HOME/Downloads/reality-check-practice/engine/.venv/bin/python"
"$RC_PY" -m data_pipeline.sim.fixture_composition --bolt-teacher /tmp/rc-pinned-fixture-bolt.py \
    --seeds 10000 10100 10101 10102 10103 10104 10105 --verify --out /tmp/rc-fixture-order-comparison
"$RC_PY" -m data_pipeline.sim.evidence.fixture_composition.render_reference \
    data_pipeline/sim/evidence/fixture_composition/development/10000-nut-bolt.json /tmp/rc-fixture-public-demo
```

The JSON trajectories contain all requested v3 actions and reference state hashes. Reporting includes full-precision scores and hold histories. The outputs establish physical feasibility on these starts. They leave camera-only targeting, grasp recovery on unsupported poses, and hidden-task performance open.
