# Washer-to-tray challenger

The camera-only washer controller runs alongside Kazy’s published VisionIK controller. Single-bolt tray instructions delegate to the original controller. A washer target is identified by differencing the right camera against the goal, then fitting the outer and inner ring in the wrist view. The controller pinches the 60 mm rim near the tabletop, lifts above the fixture block and releases over the camera-estimated tray. It can return for up to two further attempts. It uses the published practice goal-camera calibration.

## Local evidence

Full-length public engine episodes used the native macOS MuJoCo 4.0.1 renderer and 1,200-step limit. Both tuning seeds succeeded. On the four predeclared comparison seeds the released policy scored zero throughout. The washer challenger completed 10005, 10007 and 10011 at full precision and received 4.01 partial points on 10009. Bolt seed 4 took 230 steps and scored 98.83 for both controllers in this native runtime. Three focused routing tests passed and the exported candidate passed all ten official self-test checks in the pinned ARM64 v13 policy image. [Paired evidence](evidence.json)

The benchmark provides only the wire observation to the policy. Its optional diagnostic output records simulator part poses after a policy decision for development review. In native runs the engine renders the policy cameras at each policy decision and advances every physics step. These results do not cover hidden tasks, real camera calibration or a judged AMD64 rollout.

## Reproduce

Prepare Kazy’s pinned release in the team checkout. Use the native participant-engine Python with NumPy, MuJoCo and OpenCV available. Run from the team repository root.

```sh
python -m evaluation.challengers.washer_tray.benchmark --seeds 10005 10007 10009 10011 4 --baseline --cap 1200 --out /tmp/washer-baseline.json
python -m evaluation.challengers.washer_tray.benchmark --seeds 10005 10007 10009 10011 4 --cap 1200 --out /tmp/washer-candidate.json
python -m unittest evaluation.challengers.washer_tray.test_washer
python -m evaluation.challengers.washer_tray.export /tmp/washer-export
```

The export combines the committed upstream controller files with `washer.py` and sets the entry point to `washer:WasherTray`. It consumes the unchanged Kazy HF calibration revision recorded in the evidence. The exported directory includes the original attribution and official self-test. No submission was made.
