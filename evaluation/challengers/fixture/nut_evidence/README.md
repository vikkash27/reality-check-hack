# DEX-6 M30 nut placement

The public-observation nut controller seated the M30 nut in its matching 51 mm pocket on **16/16** tested seeds, including eight fresh cases for both perception and control. On each run, the competition engine confirmed the released nut was at rest in the correct seat at step 1,200. Each run earned 7.50 partial points for the official two-part task. The smaller bolt was left in its starting location.

| Public seeds | Role | Final nut goals met | First measured placement (steps) | Final nut centre-to-goal distance (mm) |
| --- | --- | ---: | ---: | ---: |
| 0–3 | Controller development | 4/4 | 248–408 | 0.57–2.10 |
| 40–43 | Controller spot check after freeze | 4/4 | 240–416 | 0.41–1.63 |
| 56–63 | Fresh after both components froze | 8/8 | 232–416 | 0.77–2.40 |

The shared perception module had previously evaluated still images from seeds 24–55. The second row is independent of controller tuning. The eight fresh episodes also completed without a scorer violation. Total measured policy time per episode ranged from 0.068 to 0.123 seconds across all 16. All runs use separate native MuJoCo episodes, public variation, three-view JPEGs and the full 1,200-step cap. [Dev and spot-check records](isolated-v1.json) · [Fresh records](fresh-v1.json).

## Method

The initial side image and goal photograph supply a nut location and matching pocket. The hand moves to an observation pose and refines its estimate from the wrist camera. For a nut resting on an edge, the skill closes the jaws, sweeps across the upper side of the nut and observes the resulting pose again. On development seeds 1 and 2 this tipped the part flat. A local fit to the six visible flats brings the grasp centre into register and estimates the yaw modulo 60 degrees.

The controller closes around opposite flats and measures how far the palm shifted while the fingers contacted the table and nut. It predicts the carried nut's offset through the wrist rotation, positions it above the pocket, opens the jaws and retreats. The native scorer checks final placement independently. Before grasp-offset compensation, development seeds 0 and 3 lifted the nut but missed the pocket. This control method uses pose estimates from images and measured palm feedback, an example of position-based visual servoing. [Chaumette and Hutchinson, *Visual Servo Control, Part I*](https://faculty.cc.gatech.edu/~seth/ResPages/pdfs/ChaHut06.pdf).

## Handoff and reproduction

Core simulation/evaluation work, coordinated by Vikkash. Initial integration commit `29aff5d`. Frozen `nut.py` SHA-256 is `d3d6053c9be143896aec933c7c9ba2c46be3ac7448964a1e3ff0bd070183b1b8`. Each JSON records the full exported source hashes, per-episode action digest, initial state, stage transitions and evaluator decisions. The engine pack is `f864e36a1fd1d948222db176a43043a7e3b8db03`, run on local Apple Silicon with MuJoCo 4.0.1 and CGL.

```sh
export PYTHONPATH=.:rc_sdk:.local/playground/cv413
engine_python="$HOME/Downloads/reality-check-practice/engine/.venv/bin/python"
"$engine_python" -m unittest discover -s tests -p test_fixture_nut.py -v
"$engine_python" -m evaluation.challengers.fixture.benchmark \
  --skill nut_to_pocket --seeds 0 1 2 3 40 41 42 43 --out /tmp/nut-spot-replay.json
"$engine_python" -m evaluation.challengers.fixture.benchmark \
  --skill nut_to_pocket --seeds 56 57 58 59 60 61 62 63 --out /tmp/nut-fresh-replay.json
```

The target dimensions and final registration are specific to the public M30 part and 51 mm seat. Other part sizes, hardware transfer and full two-part completion require separate verification. These isolated trials start the nut skill at reset, and the router holds after the retreat.
