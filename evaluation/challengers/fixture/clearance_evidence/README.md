# Clearance during a second-skill bolt regrasp

On the predeclared public fixture panel (0–3 and 64–71), the isolated clearance candidate completed **11/12**, up from **10/12** for the frozen camera-guided controller. Mean native score increased from **64.71 to 70.03**. All 11 other episodes produced exactly the same wire-action hash as the original. Seed 3 retained its original distractor failure. [Matched results](paired.json)

| Seed 71, nut first | Frozen | Clearance candidate |
| --- | ---: | ---: |
| Engine score | 9.57 | 73.46 |
| Last step | 1,200 | 923 (complete) |
| Steps with robot contact against previously seated nut after handoff | 106 | 0 |
| Final nut distance to seated reference | 6.73 mm | 2.47 mm |
| Final M16 distance to seated reference | 0.72 mm | 0.15 mm |

The robot's `tool0` wrist coupling touched the seated nut from steps **473 through 578**. The scorer recorded an unmet nut goal from step 473 to the end. These contacts occurred while the robot pitched the leaning bolt down for a flat regrasp. The planned bolt drop was about 176 mm from the pocket, yet the bracket extended back over the nut. The evaluator sampled physical contacts on every simulation step after handoff and independently reproduced the frozen action digest. [Contact intervals and final scorer decisions](contact71.json)

The candidate estimates the bracket's rearward reach from its 131.4 mm offset, the known bolt-in-gripper offset and the 0.94 rad laydown pitch. The router enables it after finishing the nut skill. It checks the swept region against the pocket inferred from the public goal photograph. When the region enters a 70 mm pocket clearance, it shifts the laydown sideways toward the fixture's pocket end, using the observed bore-to-pocket direction. The seed-71 offset was +90.86 mm in base X and −4.03 mm in base Y. Both fasteners finished released and at rest without a violation. A preliminary forward slide preserved the nut but failed the bolt goal, earning 7.50. [Controller](../clearance.py)

Seed 71 informed development, so its replay demonstrates a targeted repair. The other 11 seeds check for regressions. They do not establish a transfer success rate on new layouts. The measured release candidate SHA-256 is `787534493da8f79c83cbe3d72a5d769e4c2043019f284820a2a512957a29a059`. Initial-state hashes match the frozen control on all 12 runs.

## Handoff

The evaluation runner constructs `ClearanceBoltSkill(protect_pocket=after_finished_nut)` during bolt activation and stages it alongside the frozen modules in a temporary export. The candidate can advance to a fresh paired panel with the separately developed bolt-identity fix. The combined policy requires its own measurements. [Isolated routing and paired runner](run.py) · [Evaluator-only contact audit](contact.py)

```sh
export PYTHONPATH=.:rc_sdk:.local/playground/cv413
engine_python="$HOME/Downloads/reality-check-practice/engine/.venv/bin/python"
"$engine_python" -m evaluation.challengers.fixture.clearance_evidence.run --out /tmp/clearance-matched.json
"$engine_python" -m evaluation.challengers.fixture.clearance_evidence.contact /tmp/clearance-71-contacts.json
```
