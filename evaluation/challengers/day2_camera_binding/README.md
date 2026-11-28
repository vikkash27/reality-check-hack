# Spatial nut selection from matched camera goals

On four fresh local layouts, the challenger made **7/8** released, at-rest placements versus **2/8** for grey-kit `7dc723c`. It gained five placements and preserved both incumbent successes. It made no contact on nine contradictory requests. The incumbent moved the nut depicted in the goal on four text-only swaps, completing the picture while contradicting the requested source. Both arms completed the public tray and fixture controls with byte-identical applied actions. There were zero protective stops, scorer violations, decoy moves above 10 mm or clamps in either arm. [Paired summary](evidence/local-summary.json) · [Champion](evidence/local-champion.json) · [Challenger](evidence/local-challenger.json)

The two target nuts use the same public M30 mesh and start on the table beside a washer. The same reset is tested with both near and far instructions and the corresponding photos. It also receives text-only and photo-only swaps. One additional intervention shows the requested source in the pocket while text requests the tray. The evaluator verifies physical distance ordering before either arm runs and independently matches current and goal JPEG, physics and proprioception hashes. Contradictory cases report contact and displacement separately from the physical goal scorer.

The candidate reuses the calibrated fixture and tray-occupancy check from `785ce03`. It ranks current nut candidates relative to the registered tray, then requires decisive right-view departure of the requested source. The left view can veto when it gives stronger contradictory evidence. It is sometimes occluded at home. The wrist goal confirms a part at the tray. The existing wrist-refined nut executor performs the move. Public routes delegate to the frozen participant. The failed local case 7144204 far bound the correct nut but classified its pose as edge-on, attempted an edge recovery and failed to contact it. The scorer verifies settled placement here. The challenger adds no new autonomous post-release verifier.

On two disjoint Modal CPU layouts, the challenger completed **3/4** valid requests versus **1/4**, with two gains, zero losses and no contact on five contradictions. The champion contacted a nut on both text-only swaps. The challenger abstained on one valid request because the comparison nut was unobserved. The two panels produced **10/12 versus 3/12** valid completions and no losses. Neither arm incurred a stop, scorer violation, clamp or decoy displacement above 10 mm. [AMD64 paired summary](evidence/modal-summary.json)

## Reproduce

Use the extracted portal pack `60b22acaa2deda6b93b18d8af04e178f62a7c561`, the public calibration pinned at `ab823f483316f619f091c7a2201249b8ef1f5127`, and a Python environment with the locked organiser engine dependencies and OpenCV 4.13. Choose a fresh output folder. Set `PACK`, `WEIGHTS`, `PY`, `CV_PATH` if needed, and `RUN` to absolute paths. Fetch the historical refs in this checkout or pass a Git source that already has both commits.

```sh
git fetch origin runtime/grey-kit-candidate eval/goal-contrast-v2
export RC_ENGINE_DIR="$PACK/engine" RC_WEIGHTS_DIR="$WEIGHTS"
export PYTHONPATH="$PACK/engine:$PACK/starter/rc_sdk:${CV_PATH:-}"
export RC_SAFETY_STOP=enforce RC_RENDER_OFFSAMPLES=0 PYTHONDONTWRITEBYTECODE=1
"$PY" -m evaluation.challengers.day2_camera_binding.export "$RUN/arms"
for arm in champion challenger; do
    "$PY" -m evaluation.challengers.day2_camera_binding.benchmark \
        "$RUN/arms/$arm" "$RUN/fresh/$arm" --bank fresh --record --record-seed 7144201
done
"$PY" -m evaluation.challengers.day2_camera_binding.compare \
    --champion "$RUN/fresh/champion/report.json" --challenger "$RUN/fresh/challenger/report.json"
make check PYTHON="$PY"
```

The journals follow the organiser's JSONL convention and preserve the actual three current and three goal JPEGs. Pass a journal to `python -m evaluation.rerun_journal PATH --out review.rrd` or a compatible viewer. The first recorded success was seed 7144201, near, 249 steps and 97.69. The native harness enforces a 60 s cumulative policy-call limit. It records physics, applied command and image hashes, SHA-256 of the full exported source, calibration and engine trees, selected body and seat, first contact, maximum lift, scorer status, clamps and stops. Native timings exclude HTTP. The local peak was 0.2086 s.

The AMD64 portability launcher runs bounded CPU-only OSMesa shards on different seeds 7144251–7144252. It uses the same engine tree and v13 image. Run it with the authenticated, allocated Modal environment.

```sh
"$MODAL_PY" -m evaluation.challengers.day2_camera_binding.modal_gate \
    "$PACK" "$WEIGHTS" "$RUN/arms" "$RUN/modal"
"$MODAL_PY" -m evaluation.challengers.day2_camera_binding.modal_gate \
    "$PACK" "$NEW_SNAPSHOT" "$RUN/arms" "$RUN/rc-runtime" --release-check
```

## Handoff

- **Task and ownership** ML-03 / EVAL-01, core lane, Vikkash integration. Team input `f9b931eecc4407231d894b8780c8025e2bca1522`. Policy input `7dc723c6ce81fac35d72a179f6be42bc5663d0c3`. Scope is this directory and the day-two plan.
- **Executable output** [Root-manifest candidate c11228a](https://github.com/vikkash27/reality-check-hack/tree/c11228afb56e525935cc41873a57bb8172a947c1). All 50 source files matched the tested export. Champion tree hash `89af0a077bef7774df19ccc9b65c1721236b2fda49b2a0c2b17ca6ed2edd18f6`. Challenger tree hash `0105e898a977efa38b553a51329f9764b6dd77d143bb0742b4754ed30a74850e`.
- **Frozen inputs** Engine and scorer tree `ca154939daf7f9841adffde639f1cafae994fe7a9436fc07d19b83db13d8202b`. Comparative calibration tree `85e21066286a3c1c6a48f8fffec07c144d89fa162c1d1a4134a7e614fefb2a77`. Panel and harness hashes are embedded in each report. Confirmation parents 7144300–7144399 remain untouched.
- **Local and cold checks** `make check` with the explicit portal engine ran 283 tests, with 17 skips and no failures. The organiser self-test passed all 10 with the prepared adaptive snapshot on the offline AMD64 v13 image. The pinned image manifest is `sha256:35798e9e7beb1bad67e375b3b8b6ad4173672dd4bd72c33e182bfba9ea3850f4`. [Offline self-test](evidence/offline-v13-proposed-snapshot.txt)
- **Transported runtime** The public tray control and authored near trial both settled over the real organiser HTTP server. Full client-side time around `/act` was 0.5369 s and 0.3485 s, respectively. Startup to ready was 0.4471 s and 0.3215 s. Both used the AMD64 v13 policy runtime and the OSMesa practice renderer on CPU, offline. Both fit the live 60 s cumulative limit. [HTTP records](evidence/offline-v13-http.json) · [Modal sandbox](https://modal.com/apps/vikkash27/main/ap-ieqTDz7lSIh6m3SAkHiS9R)
- **Cost** Modal usage records estimate **$0.115** across 12 CPU sandboxes and zero GPU-seconds. This includes the two initial renderer timeouts and one harness startup retry. The renderer retry kept the same motion exports, engine and seeds, with a larger sandbox wall-clock allowance. [Provider usage](evidence/modal-usage.json)
- **Independent audit** The existing wrist-tip estimator reproduced 6/6 fitted development frames with a median 0.295 mm lateral error. Raw detection accepted one of 12 frames outside the grasp phase. Keep existing stage and grip gating. This measured static images and adds no motion-policy evidence. [Wrist audit](evidence/wrist-static-audit.json)
- **Recommendation** Keep the champion available and hand the scoped geometric challenger to Vikkash after the new public calibration revision is byte-verified. The local pose classification failure and the AMD64 unobserved comparison nut are the next fixes to evaluate. Reserve the untouched confirmation block for a combined-winner test.
- **Scope** Authored simulator evidence only. The learned selector, broader kit coverage, real arm and undisclosed tasks are outside these measurements. [Project plan and release gate](../../../docs/team/DAY_2_CAMERA_PLAN.md)
