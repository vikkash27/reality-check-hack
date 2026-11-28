# Image-grounded fastener placement

The exported challenger completed seven of eight fresh, paired episodes on two team-authored tasks. The frozen guarded fixture policy held through all eight. Each task ran once in each of the four public rooms with the participant engine's ordinary pose, camera, clutter and lighting variation. These small banks measure the two authored compositions.

| Authored task | Development completion | Fresh completion | Fresh mean score | Frozen completion and mean score, fresh |
|---|---:|---:|---:|---:|
| Nut to tray, leave washer | 4/4 | 4/4 | 95.65 | 0/4, 0.00 |
| Nut to pocket before smaller bolt to bore | 3/4 | 3/4 | 59.70 | 0/4, 0.00 |

The evaluator matched all 12 fresh source estimates to the intended bodies. The largest horizontal source error was 5.31 mm and the largest seat-centre error was 2.62 mm. No fresh episode touched the named washer or larger bolt, and the scorer recorded zero wrong-seat, decoy or order violations. The failed fresh episode, seed 46501, held the nut in its pocket and scored 8.96. The bolt executor finished its release sequence, but the bolt rested 49.48 mm from the bore reference. In the development failure, seed 46303, the controller lifted the correct leaning bolt and subsequently exhausted its regrasp attempts. The nut remained seated for 7.50 points. [Fresh paired episodes](evidence/fresh.json) · [Development paired episodes](evidence/development.json)

## Policy and integration

Stage the candidate with the export command below. Its manifest selects `fastener_goals.policy:FastenerPolicy`. It uses the existing guarded release dependencies and Kazy calibration snapshot. The export contains the policy modules and stock self-test. Observation fixtures and the native scorer live outside the export.

On a request the incumbent parser already recognizes, the challenger delegates to the existing policy. For other instructions it reads the typed part, selector, seat and order from the fixture intent parser. It binds the entire plan before moving. Right-camera goal differencing identifies moving parts, while a second pass over current RGB includes stationary candidates. Projected ISO outlines distinguish the M16/M24 bolts, M30 nut and M33 washer. The left current/goal pair corroborates motion when more than one right-view candidate qualifies. The wrist goal registers the fixture and its seats. The registered tray centre also supplies the reference for a nearer-tray selector. The same nut grasp can release into the tray or align with an M30 pocket. The smaller bolt uses the existing insertion skill and clearance-aware laydown after a nut placement.

Known limits include partial silhouettes, sizes outside the four outline templates and the fixed practice goal-wrist capture pose. Seat coordinates come from the registered fixture and its public dimensions. The executor refines grasps with live wrist RGB. A reported first-skill failure stops a sequence, but a completed release does not independently verify seating. The scorer makes that determination. The native runner strips task identifiers and passes only the instruction, six JPEGs, measured proprioception, step and an opaque episode key.

## Reproduce

Run from the repository root with an offline participant-engine Python environment, the pinned release cache and OpenCV. These are the local paths used for verification.

```sh
cache="$HOME/.t3/projects/reality-check-hack/.local"
py="$HOME/Downloads/reality-check-practice/engine/.venv/bin/python"
release="$cache/releases/kazy/4437ceb9dcab7be8e8e52ee15bed89dd37d857a3-ab823f483316f619f091c7a2201249b8ef1f5127"
export RC_ENGINE_DIR="$cache/contestant-pack/engine"
export PYTHONPATH=".:rc_sdk:$cache/playground/cv413"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1

"$py" -m unittest discover -s tests -p test_fastener_goals.py -v
make check PYTHON="$py"
"$py" -m evaluation.challengers.fastener_goals.export /tmp/fastener-candidate --release "$release"
"$py" -m evaluation.challengers.fastener_goals.benchmark --bank development --release "$release" --output /tmp/fastener-development.json
"$py" -m evaluation.challengers.fastener_goals.benchmark --bank fresh --release "$release" --output /tmp/fastener-fresh.json
```

Choose new export/report paths for each run. The benchmark runs each task and seed twice, verifies equal initial-state and six-image hashes and checks scorer transitions at every control step. Each report includes contact and lift by body, source and destination localization errors, final released/resting predicates, action hashes, policy source hashes and timings. The two office reset fixtures contain the original public JPEGs for the focused regression tests.

## Evaluation handoff

EVAL-FASTENER-GOALS is a core evaluation task owned by the evaluation lane. Input main revision was `23e7c00e2b4a5a0f792bb7947c58a4402fdeff4d`. The frozen controller was `2084299cb1cb3676bc2716820160d8ee3cb6fae8`. The participant pack was `f864e36a1fd1d948222db176a43043a7e3b8db03`. The tracked reports specify the authored pack SHA-256 and the complete staged Python hashes. Development used seeds 46200–46203 and 46300–46303. The frozen fresh comparison used 46400–46403 and 46500–46503. Room order was office, workshop, industrial bay, real cell in each block.

The 32 native rollouts took 107.14 s total on Apple Silicon, using MuJoCo 4.0.1 and OpenCV 4.13. Maximum cumulative in-process policy time was 0.40 s on a fresh episode. HTTP transport, peak memory and judged AMD64 timing were unmeasured. The ARM64 v13 offline self-test ran with calibration mounted and passed all 10 checks. Both authored step-zero observations also produced motion under that image. All five focused regression tests passed. With the participant Python, the scaffold check ran 245 tests with 10 optional skips. The host's separate Homebrew Python could not load its OpenCV library because libx265.215 was missing. [ARM64 self-test](evidence/arm64-selftest.txt)

Integrate the unsupported-instruction branch as a challenger. The next experiment is wrist-based verification after bolt release, followed by a new paired development block. The reserved final bank and official submission slot were unused.
