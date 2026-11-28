# Learned waypoint challenger

The frozen compact student completed 8 of 12 paired single-object relocations on TransferWorld. These were ten unseen physical scenes in five families. The existing ConstraintController completed 6, swapping only the student's goal photographs gave 1, and open-gripper hold gave 0. All four modes started each episode with matching native physics and public-observation hashes. The evaluator tested the released placement on the required support over six consecutive control steps, with a common 360-step cap.

| Family | Episodes | Student | Classical | Student with swapped goal | Hold |
|---|---:|---:|---:|---:|---:|
| Bin drop | 2 | 2 | 2 | 0 | 0 |
| Raised platform | 2 | 1 | 1 | 1 | 0 |
| Single-piece colour choice | 4 | 3 | 1 | 0 | 0 |
| Sphere capture | 2 | 2 | 2 | 0 | 0 |
| Upright peg insertion | 2 | 0 | 0 | 0 | 0 |

The two extra completions over classical came from choosing and placing one piece in a two-piece colour scene. Two branches shared each of two physical starts. Each branch's wrong-goal control used its sibling's three goal images with the original instruction. For other families the donor was the adjacent seed of the same family. This measures the whole system's sensitivity to the goal, including its programmed image differencing.

Sphere and peg families and shapes were absent from fitting. Bin, platform and colour choices tested new scenes from familiar families. Every correctly conditioned trial lifted the requested part at least 123 mm while in pad contact. Successful episodes took 177–201 control steps. The four misses ended with the part released. Platform lateral error was 29 mm against a 24 mm tolerance. One colour-choice piece tipped and landed 27 mm off centre. The two pegs ended upright 8.6 and 22.9 mm off centre against a 7 mm tolerance. These scores describe a small team-authored simulation panel.

## What the weights control

At reset the controller reads the wrist, left and right RGB arrays for the current and goal scenes, the instruction and measured palm pose. Handwritten code extracts a named colour, differences the photographs, finds changed colour components and projects their bearings into approximate source and destination coordinates. The cameras use the public arm geometry. Missing all bearings for either endpoint leaves the controller stationary. A vocabulary built on development instructions supplies bag-of-words features.

Seven separately fitted robust linear heads predict three-dimensional commanded palm waypoints and absolute finger opening. Each head takes its appropriate landmark and the instruction features. Supervision is forward kinematics of the teacher's final commanded joint target and the commanded opening within each phase. The phase order, assignment of source or goal landmark to each phase, downward tool orientation, initial heading, proprioceptive arrival thresholds and damped inverse kinematics are programmed. The gripper dwell comes from the training trajectories. The aperture labels are constant within each stage in this data. Every call emits four bounded increments of the commanded joint targets, up to 0.018 rad per joint per step, and one absolute opening per row. The reset plan stays fixed while measured palm position gates phase transitions. There is no learned live visual correction, regrasp or multi-object sequence.

A post-freeze ablation kept the same perception, phase logic and servo and replaced the conditional heads with the mean teacher waypoint and aperture for each stage. It completed 1/12 on the identical resets. The conditional targets therefore added value over a fixed average plan on this panel. The goal shuffle and this ablation do not isolate language understanding.

## Training and prospective evaluation

ML-03, core learning owner, started at revision `23e7c00e2b4a5a0f792bb7947c58a4402fdeff4d`. Owned paths are this directory and `tests/test_learned_control.py`. The trainer used 51 accepted, replay-verified training parents in 48 scene groups, including all six counterfactual trajectories. It used reset images and verified teacher trace labels, excluded 24 multi-relocation parents and 12 unnamed-colour cases, and never loaded a validation trajectory or any final case. The training record lists every included/excluded parent, source manifest hash and checkpoint digest.

The original screen was declared in `dbdbcce` and run on the student in `ded5975`. It completed 0/12. On a training scene, physical contact displaced the palm beyond the free-motion tolerance during finger closure and prevented lifting. Fresh confirmation cases were declared in `c2ae7b0`. The corrected student advances stationary finger phases on their demonstrated dwell, allows 12 mm arrival error during lowering and downweights large landmark residuals during fitting. Its confirmation implementation was frozen in `011cd1b`.

The confirmation checkpoint is 10,684 bytes. SHA-256 is `aac03af4f5395ec4dc18a835a260c29a5aecbcaf65f9c363e6110c0cac19b744`. A second fit reproduced those exact bytes. The local artifact is `.local/learned-control-v2/model.npz` in the experiment worktree. The fit took 0.48 s on the native Mac CPU. The 48 confirmation rollouts took 63.69 s wall time, with 659 MiB peak RSS for the evaluator process including simulation. Learned policy calls on RGB took 0.318 s summed over 747 calls. Native model construction took 0.31–3.68 ms. GPU time and metered cloud charges were zero.

The separate contract entry also drove all twelve confirmation episodes through base64-encoded quality-90 JPEG images, using the same weights and an anonymous task ID. It completed 9/12 including peg 60918, which missed on raw RGB. This was a diagnostic repeat on the same scenes. Its direct entry calls used 0.339 s across 708 calls, excluding the producer's JPEG encoding and HTTP transport. The organiser self-test returned ALL PASS on this checkpoint using the local SDK. The achromatic public sample has no named-colour cue and exercises the unresolved action. Judged-container loading, cumulative HTTP latency, real hardware and competitive fastener performance remain unmeasured.

## Reproduction

Use the worktree root, the supplied practice engine, NumPy, OpenCV and the SDK. The native evidence records MuJoCo 4.0.1, OpenCV 4.13.0, NumPy 2.4.6, Python 3.11.15 and the participant bundle revision. All large inputs and model outputs stay outside Git. Use a new output directory for each fit.

```sh
base=/Users/vikkash/.t3/projects/reality-check-hack/.local
py="$HOME/Downloads/reality-check-practice/engine/.venv/bin/python"
export PYTHONPATH="rc_sdk:/private/tmp/rc-vision-8c97/venv/lib/python3.11/site-packages"
model=.local/learned-control-reproduction
"$py" -m training.learned_control.fit --data "$base" --out "$model"
"$py" -m training.learned_control.evaluate --engine "$base/contestant-pack/engine" \
  --model-dir "$model" --out "$model/native.json"
"$py" -m training.learned_control.diagnostics --data "$base" --engine "$base/contestant-pack/engine" \
  --trained "$model" --benchmark "$model/native.json" --out "$model/diagnostics.json"
"$py" -m training.learned_control.selftest --weights "$model"
"$py" -m unittest discover -s tests -p test_learned_control.py -v
make check PYTHON=python3.12
```

## Handoff

Retain as a research challenger for colour-specified relocations. The next measurable target is millimetre-scale placement correction using observations after grasp. The competition's grey fasteners require a different grounding mechanism. The shared submission entry and its dependencies were unchanged, and the sealed final panel was never run.

Evidence includes the [training parents and source revisions](fit-v2.json), [first screen](native-v1.json), [paired confirmation with per-episode contact and placement evidence](native-v2.json), [mean-head ablation and JPEG rollouts](diagnostics-v2.json) and [actual-checkpoint self-test](selftest-v2.txt). Four focused tests passed. The shared scaffold check passed 222 tests with 43 optional skips counted in that total.
