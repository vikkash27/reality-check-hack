# DEX-10 onboard recovery student

The CPU student recovered five of six fresh right-camera-obscured misses. The frozen participant and the published single-camera verifier recovered zero. A multiview geometric rule recovered the same five, with identical commands. **Keep the student as a reproducible challenger. The learned head earned no additional terminal placements over either the multiview rule or the opening-only competitor.**

## Terminal placements

Each cell counts placements on six fresh, matched public lying-M30 parents. The panel was frozen with the code and model at `578ec6e` before the first fresh reset. All 150 runs used the organiser physics engine, enforced protective stops and full 1,200-step limit. All five arms matched on initial state, image hash, target, instruction and injected fault steps for every case.

| Condition | Frozen executor | Right-camera verifier | Opening-only | Multiview geometric | Learned multiview |
|---|---:|---:|---:|---:|---:|
| Clean | 5 | 5 | 5 | 5 | 5 |
| Right camera obscured, clean | 5 | 5 | 5 | 5 | 5 |
| Forced miss | 0 | 4 | 5 | 5 | 5 |
| Right camera obscured, forced miss | 0 | 0 | 5 | 5 | 5 |
| Three-camera blackout, forced miss | 0 | 0 | 5 | 0 | 0 |
| **Total / 30** | **10** | **14** | **25** | **20** | **20** |
| **Mean episode score** | **33.37** | **45.95** | **80.77** | **64.69** | **64.74** |

On the first fresh office parent, 98146004, the original executor transferred empty. The right-camera verifier held. The student inspected a new vantage, saw the bolt retained on the tabletop in the left view, then retried and placed it for 87.4013 points. The geometric control matched its entire command sequence. The opening-only competitor retried immediately and scored 88.2795.

The geometric rule and student produced identical applied-command hashes on 29/30 cases. On 98146018 with an unobscured miss, the student retried immediately and scored 96.6812. The rule took a second look first and scored 95.1450. On five reachable blackouts the student and geometric rule moved to the observation vantage, then held. The opening-only policy authorised a retry while blind. The fault harness restores camera input during retry and approach, so those five placements measure a temporary sensor fault. Persistent sensor loss remains untested.

On workshop parent 98146006 the frozen upstream approach never reached lift across any arm or condition. All 25 of those runs remain in the denominator. Across the 12 clean and obscured-clean cases the student issued zero post-grasp retries, including all ten successful grasps. Across all 150 runs there were zero wrong-part contacts, wrong-part moves over 1 cm, protective stops, speed clamps or terminal violations. The first failed parent can enter the executor's native approach retry without ever invoking the recovery head.

[Every episode, including stage traces, actuator hashes, contacts, scores and HTTP timing](evidence/episodes.jsonl) · [Paired totals](evidence/summary.json) · [Predeclared conditions](panel.json)

## Training and runtime interface

Training used the 16 authorised Gemini decisions on six existing training episodes across two parents, 984504 and 984506. No stock demonstrations were added. The fitter pins the JSONL SHA-256, parent set, training permission and verification flag. It joins each row to the original PNG packet and confirms the packet record matches. Only the categorical teacher action supplies supervision. The 34 previous heldout labels were excluded. The six fresh parents are disjoint from the two training parents, original five evaluation parents, ACT's reserved 16 seeds, original opening-control partitions, promotion and final seed banks, the Run 88 sealed kit panel and the frozen 300-parent manifest.

The deployed head fits a regularised four-class RBF kernel classifier on nine numeric features. These are measured gripper opening, measured palm height, image availability in each current view, and the fraction of goal-changing source pixels in each side view resembling the initial object or the cleared background. It uses the wrist view for availability and the side views for source evidence. It receives no identifiers, paths, step, seed, teacher commentary, teacher checkpoint string, condition, offline outcomes or future frames. The inherited lift/settle events determine when the controller asks for a decision. Primitive legality and per-episode retry and reobserve limits are enforced separately. Gripper opening and palm height can be highly predictive on these two training parents. The simple controls quantify that limitation.

The student matched 16/16 teacher decisions on the training set. The published comparator uses the exact frozen opening coefficients and participant logic from `6fc8429`. The published geometric verifier is `c0e6445`. The additional multiview geometric rule consumes the same observations and uses the same primitives as the student. All arms retain executor `7dc723c`. No FLUX feature extraction or GPU training was used.

[Input features and training labels](evidence/train_features.jsonl) · [Data, model, source, pack and calibration hashes](evidence/provenance.json)

## Runtime qualification

The 150 closed-loop runs used local Apple M4 Pro CPU physics, MuJoCo 4.0.1 and the SDK HTTP server. The student's slowest episode used 1.231 s of cumulative HTTP time. Its maximum load time after import was 9.8 ms. Worker concurrency affected local timings.

The identical student code and standalone weights also passed the organiser loader and self-test in the offline Linux/AMD64 v13 judge image, 10 checks passed, zero skipped. Its HTTP server replayed all 85 public observations from the first fresh recovery. Across that episode it took 1.547 s of cumulative HTTP time, p95 39.3 ms per call, and 0.700 s to readiness. All action shapes matched the closed-loop episode and the greatest absolute command difference was 1.66e-12. Participant RSS measured after replay was 265 MiB. This was a recorded-input parity and latency check on cloud CPU. Only the Mac rollouts measured terminal outcomes. No official submission or hardware trial was made.

Modal reported 20.00 CPU core-seconds, 40.00 GiB-seconds of memory and zero GPU-seconds across three sandboxes. One instrumentation attempt finished the organiser self-test but encountered an unavailable peak-RSS counter. Its resource use is included. The final run recorded RSS and completed action parity. The local episode timers totalled 484.49 seconds across parallel workers, excluding setup.

[Standalone AMD64 self-test and replay](evidence/standalone_amd64.txt) · [Matched-panel snapshot AMD64 check](evidence/amd64.txt) · [Metered sandbox usage](evidence/modal_usage.json)

## Reproduce

Use the pack and calibration revisions in the provenance receipt. Set `PY` to a Python with the recorded NumPy, OpenCV, Pillow and MuJoCo versions, `PACK` to the extracted practice pack, `CALIBRATION` to its frozen participant weight snapshot, and `RUN` to an empty output directory. `TRAIN_PACKETS` points to the original Gemini pilot's `packets_distill_train` directory. The pilot's documented train export can regenerate it. `OPENING_MODEL` points to the opening competitor's `frozen/model.json`, SHA-256 `809561e7b7a0c36b641fe11f439d673fced7c96ec2ae2af95f3ed10d8135de73`. The Git objects for the four pinned workstreams must be available locally.

```sh
mkdir -p "$RUN"
export RC_ENGINE_DIR="$PACK/engine" PYTHONPATH=".:rc_sdk:$PACK/engine"
"$PY" -m training.onboard_reobserve.train "$TRAIN_PACKETS" "$RUN/model.json"
"$PY" -m training.onboard_reobserve.export "$RUN/participants" "$CALIBRATION" "$OPENING_MODEL" --model "$RUN/model.json"
"$PY" -m unittest training.onboard_reobserve.test_student -v
make check PYTHON="$PY"
for arm in baseline verified opening geometric student; do
  "$PY" -m training.onboard_reobserve.bench "$RUN/participants" "$arm" "$RUN/results/$arm"
done
mkdir -p "$RUN/report"
"$PY" -m training.onboard_reobserve.report "$RUN/results" "$RUN/report"
"$PY" -m training.onboard_reobserve.capture "$RUN/participants" "$RUN/results/student/98146004-right_obscured_miss.json" "$RUN/episode.jsonl.gz"
```

For the student alone, omit the opening-model positional argument. The exporter can regenerate the exact fitted head from the checked-in training features on the recorded platform. Alternatively, pass the byte-identical external head with `--model`. The final branch tree stores the fit recipe, training features and digests. The initial freeze commit also contains the 2,875-byte head, which was removed from the branch tip.

```sh
"$PY" -m training.onboard_reobserve.export "$RUN/standalone" "$CALIBRATION"
RC_SDK_DIR="$PACK/starter/rc_sdk" PYTHONPATH="" "$PY" "$RUN/standalone/student/scripts/selftest.py" --weights "$RUN/standalone/weights"
# With Modal installed, replay the captured observations inside the digest-pinned judge image.
python -m training.onboard_reobserve.runtime_check "$RUN/standalone" "$RUN/episode.jsonl.gz" "$RUN/standalone-amd64.txt"
```

## Handoff

DEX-10, learning lane, core implementation by Codex for Vikkash. Input pilot `31fee61e`, frozen candidate `578ec6e`. All changes are scoped to `training/onboard_reobserve`. Local verification passed 286 scaffold tests with 11 skipped and all three scoped tests passed. The system Homebrew interpreter had a broken OpenCV/x265 linkage, so scaffold verification used the experiment Python. No new project dependencies. Keep the shipping executor and the simpler controls available. The next discriminating test would require independent cases in which measured opening is ambiguous and camera information changes the correct terminal action.
