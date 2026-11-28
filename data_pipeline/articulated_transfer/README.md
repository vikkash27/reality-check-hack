# Threaded mechanism probe

A CPU development probe for a pre-engaged nut advancing onto a bolt and a
pre-engaged lid unwinding and lifting away. It uses the practice runtime's
MuJoCo 4.0.1. Run from the repository root with that interpreter.

```sh
PYTHON=~/Downloads/reality-check-practice/engine/.venv/bin/python
"$PYTHON" -m data_pipeline.articulated_transfer.benchmark
"$PYTHON" -m unittest discover -s tests -p test_articulated_transfer.py -v
```

A MuJoCo equality couples axial travel to relative rotation at the sampled pitch.
A world-axis torque drives the fastener. The stationary-body case braces the
base using another equality. The unbraced case lets the base react and spin.
Reduced drive torque models loss of grip authority. Gravity and contact are
disabled. The lid releases its helical equality on crossing one positive turn,
then an axial force tests clearance. Its remaining slider guides the lift.

Each control uses the forward case's seed and physical parameters. The wrong
direction reverses rotation. The lid has two extra controls, axial pull alone
and full forward rotation with the release disabled.

The 50 development cases in [results.json](results.json) use seeds 17, 29, 43,
71 and 101. Forward completed in 10/10 cases and controls completed in 0/40.

- Nut advance reached 2.60–3.31 mm over 7.61–8.15 radians. Reverse drive
  moved the nut outward by the same amount.
- Low torque and loss of bracing kept relative rotation below 0.67 radians.
  The unbraced base rotated 9.19–9.37 radians.
- Released lids moved another 64.55–84.70 mm under axial pull. With release
  disabled, comparable forward rotation gave less than 0.08 mm of pull travel.

Completion here measures the mechanism and the scripted drive. Alignment,
thread start, real thread contact, cross-threading, grasp slip and free-body
lid handling require further tests. The UR12e and Robotiq are absent from this
probe. The drive applies wrenches directly and cannot be replayed as policy
actions. These development seeds provide no holdout or policy accuracy claim.
