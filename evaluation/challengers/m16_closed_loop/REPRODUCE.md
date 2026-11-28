# Reproduce DEX-13

The baseline participant source is Git tree `7dc723c6ce81fac35d72a179f6be42bc5663d0c3`. Both candidate freezes use that tree plus the `held_tip.py` file and the two hooks installed by `export.py`. Native episodes import the actual participant manifest entry. Release targets use the five-file Kazy calibration snapshot at revision `ab823f483316f619f091c7a2201249b8ef1f5127`. The CPU launcher checks the two executable calibration files by SHA-256. The report and panel argument select the experiment. Use team commit c2c47aa for the original fresh panel, 34b90ba for its leaning panel, and da30442 for the final depth panel. The final participant was frozen at c02ddc9. Only evaluator spawn jitter, its declaration and test fixtures changed at da30442.

Set `PACK` to the extracted portal archive with `PUBLISHED_FROM=60b22acaa2deda6b93b18d8af04e178f62a7c561`, `WEIGHTS` to that calibration directory, and `OUT` to a new temporary directory. Run from the team repository root. The local Python environment needs NumPy, OpenCV 4.13, MuJoCo 4.0.1 and the organiser SDK. The launcher needs an authenticated Modal Python environment.

```sh
d=evaluation/challengers/m16_closed_loop
mkdir -p "$OUT"
python "$d/export.py" "$OUT/base"
python "$d/export.py" "$OUT/candidate" --candidate
export RC_ENGINE_DIR="$PACK/engine" RC_WEIGHTS_DIR="$WEIGHTS"
export RC_SDK_DIR="$PACK/starter/rc_sdk"
export PYTHONPATH="$OUT/candidate:$RC_SDK_DIR:$PWD"
python -m unittest evaluation.challengers.m16_closed_loop.test_tip
(cd "$OUT/candidate" && python scripts/selftest.py --weights "$WEIGHTS")
python "$d/episode.py" "$OUT/base" public 3 office 0 > "$OUT/base-3.json"
python "$d/episode.py" "$OUT/candidate" public 3 office 0 > "$OUT/candidate-3.json"
python "$d/launch.py" depth "$PACK" "$WEIGHTS" "$OUT/depth"
python "$d/summarize.py" depth "$OUT/depth" "$OUT/reports"
```

Each paired physical receipt records room, yaw, initial state and six-image digests, terminal position and rotation, goal tests, first achieved goals, maximum displacement for every part, robot contacts by part, insertion-phase bolt/fixture contact steps, measured safety peaks, active protective stops, clamp counts, whole-episode scores, steps and cumulative in-process policy time. The clock excludes HTTP transport. End-of-control-step contact counts can miss brief contacts between samples. JSONL stores one independent baseline/candidate pair per line. Evaluator information is collected after participant dispatch and never enters its packet.

The `correct_tip_in_jaws_at_insert` field is an evaluator-only geometric proxy. At the first insertion command the M16 tip must be within the held-tool envelope of X −85 to −20 mm, |Y| ≤10 mm and Z 90 to 165 mm. It distinguishes a nominal insertion call from bringing the requested part to the bore. A missed upstream stage can still reflect an achievable physical layout. Reaching the bore does not guarantee a released, stable seat.

For the earlier shallow-only panels, extract the experiment folder from each recorded team commit and invoke its launch.py from the repository working directory. Pass fresh or leaning as recorded in the receipt. The summary utility in the latest team checkout can verify any panel. The development JPEGs and lossless Linux crops came exclusively from nonsealed diagnostic episodes.
