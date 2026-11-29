# Optical entrant perception

RUNTIME-OPTICAL · Vikkash · CORE · input 1a103477989c7e093e9132e86be3e0527bbead57 · branch runtime/mod-optical-fallback. Owned files are optical_perception.py, test_optical_perception.py and this handoff. The candidate runs on CPU. No model weights, simulator import, task ID, seed or generated object list enter the provider.

## Runtime contract

Instantiate OpticalPerception(), call warmup(), then set_observation(obs) before predict(bgr, role) for the current and goal cameras. The observation hook reads only goal, images and proprio. The BGR arrays must decode from that observation. Results have detections, fixture_keypoints and camera_from_fixture. Left returns an empty prediction. The two remaining cameras use the frozen participant's RGB silhouette registration, calibrated wrist mount, measured proprio and public fastener outline models. Both cameras must corroborate a class. Low separation, occlusion or absent fixture registration can produce an empty observation.

For a local candidate place the full frozen participant export on PYTHONPATH alongside the generic package and the organiser SDK. The frozen participant modules come from c11228afb56e525935cc41873a57bb8172a947c1. This implementation imports its kit_choice.kit_models, fixture.perception, vision, registration, kinematics and their dependencies. The simple import of kit_choice also pulls in fixture.bolt through the frozen participant's grounding module. The generic controller owns all routing and actuation.

## Reset evidence

Test environment /private/tmp/c-expert-lerobot/bin/python and /private/tmp/rc-skills-v2-candidate, OpenCV 4.13. The held-out scorer JPEG-encodes all six original RGB frames at quality 90, 4:4:4. These reset samples contain no measured proprio. A wrist fixture-silhouette agreement of at least 0.90 is required to use the measured goal-wrist registration. The scorer uses instance masks and authored tasks only after generating predictions.

- The confirmation set spans 20 held-out authored task combinations and seeds 900017–900018. All 40 registered. Ten complete plans matched, 30 abstained. Mask IoU >= 0.5 for 90/90 current masks and 29/30 goal masks. Median reset observation and plan time was 0.092 s. Receipt /private/tmp/rc-optical-confirmation-v3.jsonl, SHA256 9589943dcac0ea4c5159a8e3ffc8b238626ee9b3d94e540eb25d0b011850d807.
- The locked set covers the same 20 combinations at seven different seeds 900001–900007. All 140 registered. Thirteen complete plans matched, 126 abstained and one selected the wrong bolt size. Mask IoU >= 0.5 for 261/300 current masks and 62/62 goal masks. Median time was 0.091 s. Receipt /private/tmp/rc-optical-locked-v3.jsonl, SHA256 cc04a0ada1a4b21a290b97fed5a48b456cc5d0aa2a2d64579d93abbd0899f1e9.

Reproduce with PYTHONPATH=.:rc_sdk:/private/tmp/rc-skills-v2-candidate and the interpreter above. Run -m unittest evaluation.challengers.modular_scripted.test_optical_perception for the blank-image and degenerate-stereo regressions. Run -m evaluation.challengers.modular_scripted.test_optical_perception --held-out /private/tmp/mod-goal-confirmation or /private/tmp/mod-goal-locked for the frame results.

Status VERIFY. C owns explicit constructor selection and runtime wiring. E owns closed-loop physics and comparison with the champion. No release qualification is established by the reset evidence.
