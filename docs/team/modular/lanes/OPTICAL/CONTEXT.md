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

## Aperture-edge revision

The wrist and side cameras now fit the observed rim to the public bore and hex mouth profiles. A contour within four pixels of the frame boundary is withheld because clipped bolt tips can resemble shorter hardware. The 140 locked resets improved to 34 correct complete assignments, 106 abstentions and zero wrong assignments. The 40 confirmation resets improved to 11 correct, 29 abstentions and zero wrong. All 180 fixture registrations succeeded. Mask IoU >=0.5 was 239/276 current and 62/62 goal on the locked set, and 90/90 current and 29/30 goal on confirmation. Median reset inference including planning was 0.093 s on both sets. The locked panel informed the fix, so these are paired diagnostic results on the same scenes. Receipts /private/tmp/rc-optical-locked-v5.jsonl and /private/tmp/rc-optical-confirmation-v5.jsonl have SHA256 054cedef9cd068d6537beb6a2d350e6004346d2229936d552fbf6dd28713230f and 40c307aab1cd4668f2d2d44f6e9d20d966ff344cd940f244f274d9c5193e59b6.

The first live physics smoke with the prior provider a534aeb scored 0/2 on training parents, both reaching 1,200 steps. Fixtures registered but both source/goal assignment scans abstained. Evidence /private/tmp/rc-e-optical-train-smoke-a534aeb-native. Runtime build and submission remain with the coordinator.

## Three-camera revision and 60 fresh training parents

The left tripod now participates when its observed fixture hull supports registration. The provider fits each fastener against all registered camera pairs, merges hypotheses by position and rejects conflicting sizes. It uses the existing generic skill's physical bolt geometry across inclinations. The left calibration starts from the frozen participant's grounding.left_support camera and fits the observed fixture outline. Public goal/task routing remains in the generic controller.

The separate CPU-only perception diagnostic used 60 newly rendered train_v1 parent resets, seeds 7010000–7010059 on the first 20 training tasks cyclically. Each carries the three current JPEGs, three goal JPEGs and measured proprio. The authored answer is scored after the optical call. No final-gate samples were read for the revision. The previous provider gave 24 correct complete plans, two wrong and 34 abstentions. The three-camera provider gave 38 correct, one wrong and 21 abstentions. At least one intended source was localized in 53/60 versus 44/60. The remaining wrong assignment was a larger fastener mistaken for an M20 nut. Baseline and challenger receipts are /private/tmp/rc-optical-60-train-v5.jsonl and /private/tmp/rc-optical-60-train-v6.jsonl (SHA256 9641fa5fe2b3e32903cb207f3a8d83089e2b751a27ab3dd9f632c1d32c717f8d and b84a0616f614096d4cabffe35457790ed371c3c09e0a438198c95957d5fbba86). These are reset diagnostics. Physics promotion remains with E.

Standalone reproduction uses /private/tmp/rc-optical-eval60.py and directory /private/tmp/rc-optical-training-7010000-7010059. The frozen archive MUST precede evaluation/challengers on PYTHONPATH because the research tree contains a different fixture.perception. The normal composed participant provides its frozen dependencies at the top level.
