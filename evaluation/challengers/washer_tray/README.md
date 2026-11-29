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

## Release-height trial on the current pack

The isolated frozen-v3 export at `7dc723c` completed 10 of 13 matched public tray starts. Raising the washer release and open palm heights from 181 to 220 mm above the tabletop completed 12 of 13. Every baseline success was preserved. Mean score across these diagnostic cases rose from 74.25 to 92.77. The bolt regression produced identical actions. [Paired results](release_height_evidence.json)

Seed 10009 was used to diagnose the change. Its washer was grasped, lifted and transported successfully, then moved sideways during the final descent before opening. Raising the release recovered that case. The eight prospective washer seeds were declared after freezing the change and before execution. They improved from 6/8 to 7/8 completions. Seed 941013 still lost the washer during descent and needs a separate investigation of tray localisation and clearance.

Install the change in an isolated prepared export. When composing the chromatic-rim detector, install that detector first. The release installer checks the complete washer source checksum, supports repeated installation and rejects source drift before writing.

```sh
python -m evaluation.challengers.washer_tray.release_height "$CANDIDATE_EXPORT"
python -m unittest evaluation.challengers.washer_tray.test_release_height -v
python -m evaluation.challengers.washer_tray.release_benchmark \
  --policy "$CANDIDATE_EXPORT" --weights "$KAZY_WEIGHTS" --engine "$ENGINE_DIR" \
  --seeds 10005 10007 10009 10011 4 --out /tmp/washer-release-paired-candidate.json
```

Use separate processes and new output paths for baseline and candidate. The reusable runner takes an explicit policy export, weights and engine and gives every episode its own policy instance. The tested candidate washer hash is `47dd03b679e81f347d81bf63c40ea074d4387ebf48e7750a8f89367ce50fc37c`.

EVAL-03-MODULAR-TRAY used team input `f9b931e`, pack `60b22ac`, MuJoCo 4.0.1, OpenCV 4.13.0, NumPy 2.4.6 and the pinned Kazy calibration. Five routing/installer tests passed. Native macOS arm64 tests used the full 1,200-step horizon. Exact offline AMD64 practice, fixture regression, HTTP timing, memory and hidden-task performance remain unmeasured. The evaluated helper changes two height constants and needs no model training or additional runtime dependency.
