Task ID: eval/bolt-to-tray
Human owner: Kazy
Agent / provider: Codex, core implementation with scoped tray/review workers
Lane: CORE
Status: DONE (first bolt practice milestone)
Input code revision: c19452efecee822d84b6e32a4c5d4dbef91060e7
Owned paths: evaluation/challengers/vision_ik/
Output: eval/bolt-to-tray; exact measured Python hashes in placement-report.json
Artifacts: placement-report.json, README.md; full journals/replay in local practice-runs/bolt-to-tray/candidate3

What changed: camera-derived tray position and orientation; raised grasp waypoint;
carry/lower/release/retract; timed close/open despite contact displacement;
bounded recovery retaining the camera-local object prior; tests for state and vision.

Verification: python -m unittest discover -v in this directory (12 pass);
exported scripts/selftest.py --weights ../empty-weights (10 pass, ALL PASS);
make check (66 pass, 3 skips); native rc_runner.practice --seeds 0,2
--judged --scenario-seconds 60 --max-steps 1200.
Observed: seed 0 99.34 points/222 steps; seed 2 98.16/241; both 100% precision;
no clamps, no held actions, no safety notices; about 0.2 s full HTTP /act per rep.

Not tested: rc-policy-v13, real arm, hidden tasks, broader untouched seed bank,
judged cold startup/memory. Washer and fixture instructions still hold open.
Goal-camera calibration assumes the public practice renderer's fixed capture pose.
No official submission, public repository or HF model publication performed.
Native local development allows empty weights; submission loading must validate
its own nonempty model/config snapshot. Root manifest selects TeamPolicy, so
integration must explicitly select/export this challenger before a submission.

Hypothesis: finishing the existing camera grasp primitive yields a scoring bolt policy.
Dataset/model: no trained weights; calibration from public pack f864e36.
Compute: local Apple M4 Pro/CGL, no cloud spend.
Compare: input seed 0 0 points at 1,200 steps; final seed 0 99.34 at 222 steps.
Recommendation: retain as the bolt practice baseline. Build washer pickup next,
then evaluate untouched seeds and the exact judged image before promotion.
Dependencies changed: none; already available NumPy/OpenCV only.
