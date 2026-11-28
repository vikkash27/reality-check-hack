# Gemini Neon AMP-style Phase Planner Pilot (DEX-10 / DEX-16)

**In a bounded 54-episode CPU MuJoCo pilot across five untouched independent layouts, an observation-only multimodal phase planner (Gemini Neon) completed 8/18 episodes (mean score 46.59) versus 6/18 (36.15) for the DEX-10 handcrafted recovery (`VerifiedPolicy`) and 4/18 (25.55) for the frozen shipping executor (`7dc723c`), with zero protective stops, zero speed clamps, and zero wrong-part contacts.**

Both gains over handcrafted recovery came from the `right_obscured_miss` condition (`+2` physical placements: **92.54** and **95.39** points vs **0.00** for both controls). When the right side camera was blanked grey after a missed pickup, the handcrafted right-camera patch check abstained (`recovery_hold`), whereas the generalist planner visually fused live `wrist` + `left` RGB with gripper proprioception, executed a bounded geometric **`reobserve`** vantage primitive to clear wrist/fixture occlusion, verified the lying M30 bolt on the tabletop, authorized **`retry`**, confirmed the second grasp visually, and completed physical placement in the tray. On the negative control (`right_obscured_clean`), the planner preserved the clean grasp via **`continue`** (**103.11** points, zero false retries). On the total visual blackout control (`all_obscured_miss`), it executed **`reobserve`**, verified all three cameras remained blank, and routed safely to **`safe_hold`**. On the already-seated washer control (`seated`), it selected **`safe_hold`** at step 0 (**151.44** points in 6 steps).

![AMP reobserve recovery progression](evidence/reobserve_recovery_sheet.jpg)

## Pilot Design and Scientific Controls

Inspired by Apple's Agentic Manipulation Policy (AMP) plan/observe/act/verify loop, this offline pilot separates **high-level visual phase decisions** from a **small fixed geometric primitive library** wrapping the exact frozen `7dc723c` tray executors (`BoltTransport` / `WasherTray`):

| Fixed skill | Geometric / control behavior |
|---|---|
| `continue` | At `pre_grasp`: start geometric pickup. After `lift` / `reobserve`: proceed to `transfer -> lower -> release -> retreat`. |
| `reobserve` | Move smoothly (damped IK, `max_increment=0.024 rad`, preserving closed `grip=0.0`) to a safe overhead vantage (`+0.34 m` above table, `[-0.08, -0.04] m` XY offset clipped inside workspace bounds), settle, and emit a fresh 3-view blind packet (`post_reobserve`). |
| `retry` | Open gripper, retreat to approach height, re-refine on live wrist RGB, descend, close, lift, and emit a `post_retry_lift` verification packet (capped at 1 planner retry per episode, matching `verified_reacquire`). |
| `safe_hold` | Hold current joint target (`0` increment) and current gripper target safely (`planner_hold`). |

**Strict blindness and anti-leakage controls:**
- The protocol (`protocol.json`, SHA-256 `f567bc1edf63...`) and code were committed at `05ae55c6` **before** rendering any image or running any evaluation seed.
- All 5 heldout parents (`984100`, `984101`, `984108`, `984110`, `984112`) across all 4 rooms (`office`, `workshop`, `industrial_bay`, `real_cell`) were brand-new untouched seeds (`>= 984100`), deterministically shuffled into opaque IDs `CASE_01`–`CASE_18`.
- During the interactive offline loop (`--phase planner`), the runner wrote strictly public wire packets (`640×360` `wrist`/`left`/`right` RGB for start, current, and goal + `proprio` + `instruction`) with runtime assertions rejecting any privileged keys (`seed`, `condition`, `contacts`, `part_pose`, `score`, `success`, `injected_steps`).
- Gemini Neon inspected every blind packet directly (via contact sheets and runtime Python zoom/diff crops on the blind PNGs only) and committed 34 structured decisions (`evidence/heldout_decisions.json`, SHA-256 `9c5fc8ad...`) before any baseline or handcrafted arm ran.
- All three arms (`baseline`, `handcrafted_recovery`, `gemini_phase_planner`) then ran over real loopback HTTP (`rc_sdk.server.PolicyServer`) on identical MuJoCo resets (verified by exact `initial_state` and `initial_images` SHA-256 equality on all 18 episodes).

## Paired Heldout Results (18 Episodes × 3 Arms = 54 CPU MuJoCo Runs)

| Condition | Episodes | Baseline (`7dc723c`) | Handcrafted (`VerifiedPolicy`) | Gemini Neon AMP Planner | Planner Skill Trace (Reachable Cases) |
|---|---:|---:|---:|---:|---|
| `clean` | 5 | 2/5 (41.08) | 2/5 (41.08) | 2/5 (41.08) | `continue -> continue` |
| `seated` (washer) | 1 | 1/1 (151.44) | 1/1 (151.44) | 1/1 (151.44) | `safe_hold` (step 0) |
| `right_obscured_clean` | 2 | 1/2 (51.56) | 1/2 (51.56) | 1/2 (51.56) | `continue -> continue` |
| `miss` | 4 | 0/4 (0.00) | 2/4 (47.69) | 2/4 (47.69) | `continue -> retry -> continue` |
| `right_obscured_miss` | 4 | **0/4 (0.00)** | **0/4 (0.00)** | **2/4 (46.98)** | `continue -> reobserve -> retry -> continue` |
| `all_obscured_miss` | 2 | 0/2 (0.00) | 0/2 (0.00) | 0/2 (0.00) | `continue -> reobserve -> safe_hold` |
| **Total (all 18 predeclared)** | **18** | **4/18 (25.55)** | **6/18 (36.15)** | **8/18 (46.59)** | 34 decisions (`25 continue, 4 retry, 3 reobserve, 2 safe_hold`) |
| **Subtotal (10 reaching `post_lift`/`seated`)** | **10** | **4/10 (45.99)** | **6/10 (65.07)** | **8/10 (83.86)** | 8/8 recoverable/clean bolts & seated; 1/1 safe hold on blackout; 0/1 washer release (3.87 all arms) |

### Honest Failure & Limitation Accounting
- **Upstream frozen detector failures (8/18 episodes, untouched parents `984100` office and `984112` real_cell):** Because we predeclared untouched seeds without cherry-picking, two of the four lying-bolt parents timed out in the frozen `VisionIK` `approach` stage (`approach -> retry -> approach -> retry -> missing`) identically across all three arms with zero part contact and never reached `post_lift`. This shows a clear boundary: a post-lift phase planner cannot repair an upstream initial `approach` localization failure unless paired with a pre-grasp/approach visual target proposal (e.g., AMP pixel grounding as in `evaluation/amp_teacher` or a learned visual policy).
- **Washer release failure (`984101` clean, `CASE_16`):** All three arms cleanly grasped and lifted the M33 washer (`gripper=0.444`), transferred to the tray, and released it with score `3.87` (known washer-release alignment issue tracked separately).
- **Runtime & deployment constraints:** Gemini Neon runs strictly offline during development—no hosted calls are permitted or used in judging. Loopback HTTP time for `gemini_phase_planner` replaying frozen decisions peaked at `0.8116 s` per episode (`6.9689 s` across 18 episodes) vs the 90 s `/act` budget and 60 s team gate. Turning these visual decisions into an onboard judged controller requires distilling them into an offline local model (e.g., FLUX / lightweight phase verifier head loaded from `/weights`).
- **Scope:** Evaluated on CPU MuJoCo 4.0.1 (`macOS arm64`), public `bolt_to_tray` layouts only; no hidden tasks, no Modal GPU, no competition submission, and no judged AMD64 container run.

## Disjoint Student Distillation Export (Zero Heldout Leakage)

To support offline student distillation without ever turning the heldout panel into training data, we ran the exact same blind AMP loop on **two completely disjoint training parents** (`bolt_to_tray:984504` in `office`, `bolt_to_tray:984506` in `workshop`, 6 episodes, 16 decision points):
- All 6 episodes reached verified physical outcomes: 5/5 recoverable/clean episodes succeeded (`103.04`, `101.65`, `101.65`, `96.95`, `95.39` including `right_obscured_miss` via `continue -> reobserve -> retry -> continue`), and 1/1 `all_obscured_miss` routed cleanly to `reobserve -> safe_hold`.
- Exported files:
  - [`evidence/distill_train_decisions.jsonl`](evidence/distill_train_decisions.jsonl) (`16` records, `split="distill_train"`, `allow_for_training=true`, `16/16` `verified_for_distillation=true`, strictly public `student_input` verified by `assert_public_only`).
  - [`evidence/distill_train_manifest.json`](evidence/distill_train_manifest.json) (parent IDs and SHA-256 digests).
  - [`evidence/eval_decision_trace.jsonl`](evidence/eval_decision_trace.jsonl) (`34` records, `split="heldout_eval"`, `allow_for_training=false`, excluded from training by hard assertions in `distillation.py` and unit tests).

## Reproduce

```sh
# 1. Unit tests (interface, split-leakage guards, protocol integrity, state machine)
PYTHONPATH=.:rc_sdk python3 -m unittest tests/test_gemini_phase_planner.py -v
PYTHONPATH=".:rc_sdk:$CV_DIR" "$ENGINE_PY" -m unittest evaluation/gemini_phase_planner/test_primitives.py -v

# 2. Replay frozen blind decisions across all 3 matched arms on identical CPU MuJoCo resets
RC_ENGINE_DIR="$PACK/engine" PYTHONPATH=".:rc_sdk:$CV_DIR" "$ENGINE_PY" \
  -m evaluation.gemini_phase_planner.runner \
  --phase evaluate --engine "$PACK/engine" --weights "$WEIGHTS" \
  --work-dir "$RUN_DIR" \
  --decisions evaluation/gemini_phase_planner/evidence/heldout_decisions.json \
  --out-dir "$RUN_DIR/repro_out"

# 3. Reproduce disjoint student distillation export
RC_ENGINE_DIR="$PACK/engine" PYTHONPATH=".:rc_sdk:$CV_DIR" "$ENGINE_PY" \
  -m evaluation.gemini_phase_planner.runner \
  --phase distill-export --engine "$PACK/engine" --weights "$WEIGHTS" \
  --work-dir "$RUN_DIR" \
  --decisions evaluation/gemini_phase_planner/evidence/distill_decisions.json \
  --out-dir "$RUN_DIR/repro_out"
```

## Handoff

```text
Task ID: DEX-10 / DEX-16 (Gemini Neon offline AMP phase planner pilot)
Human owner: Teammate 4 (Evaluation) / Vikkash (Integration)
Agent / provider: Gemini Neon (offline development planner)
Lane: CORE
Status: DONE

Input code revision: 56d2724 (protocol/code frozen at 05ae55c6 before evaluation)
Owned paths: evaluation/gemini_phase_planner/, tests/test_gemini_phase_planner.py
Output commit / patch: see branch t3/gemini-planner-pilot
Artifacts:
  - evaluation/gemini_phase_planner/protocol.json (sha256 f567bc1e...)
  - evaluation/gemini_phase_planner/evidence/heldout_decisions.json (34 blind decisions, sha256 9c5fc8ad...)
  - evaluation/gemini_phase_planner/evidence/summary.json
  - evaluation/gemini_phase_planner/evidence/paired_results.json (54 matched CPU MuJoCo episodes)
  - evaluation/gemini_phase_planner/evidence/eval_decision_trace.jsonl (34 heldout records, allow_for_training=false)
  - evaluation/gemini_phase_planner/evidence/distill_decisions.json (16 disjoint train decisions, sha256 4267f727...)
  - evaluation/gemini_phase_planner/evidence/distill_train_decisions.jsonl (16 records, allow_for_training=true, sha256 7b3f387d...)
  - evaluation/gemini_phase_planner/evidence/distill_train_manifest.json
  - evaluation/gemini_phase_planner/evidence/reobserve_recovery_sheet.jpg

What changed and why:
  Implemented an Apple AMP-style offline plan/observe/act/verify harness wrapping the frozen 7dc723c tray executor with a fixed geometric primitive library (continue, reobserve, retry, safe_hold) and a strictly observation-only blind planner interface. Executed a real 54-episode 3-arm CPU MuJoCo pilot on 5 untouched predeclared heldout parents plus a 6-episode disjoint student distillation run on 2 separate parents.

Verification command(s):
  - make check
  - PYTHONPATH=.:rc_sdk python3 -m unittest tests/test_gemini_phase_planner.py -v
  - PYTHONPATH=".:rc_sdk:$CV_DIR" "$ENGINE_PY" -m unittest evaluation/gemini_phase_planner/test_primitives.py -v
  - evaluation.gemini_phase_planner.runner --phase evaluate / --phase distill-export

Observed result(s):
  - Heldout (18 episodes x 3 arms = 54 runs): baseline 4/18 (25.55), handcrafted_recovery 6/18 (36.15), gemini_phase_planner 8/18 (46.59); 0 protective stops, 0 clamps, 0 wrong-part contacts.
  - On right_obscured_miss: baseline 0/4, handcrafted 0/4, planner 2/4 (2/2 reachable: 92.54 and 95.39 via reobserve -> retry -> continue).
  - On right_obscured_clean: preserved 1/1 reachable grasp (103.11) with zero false retries.
  - On all_obscured_miss: routed cleanly via reobserve -> safe_hold.
  - Disjoint distill_train (2 parents, 6 episodes): 16/16 decision points physically verified, zero parent overlap with heldout.

Not tested / remaining limitation:
  - Offline development planner only; no onboard neural student trained yet and no judged amd64 Docker run or submission.
  - Two untouched heldout parents (984100, 984112) failed upstream in VisionIK's approach stage before reaching post_lift; washer 984101 failed at release (3.87 across all 3 arms).
  - Generalization to leaning/standing bolts, fixture nut/bolt seating, and hardware remains unverified.

For experiments:
  Hypothesis: Genuine multimodal visual verification + a bounded geometric reobserve/retry/safe_hold primitive library increases physical placements under side-camera obscuration while preserving clean grasps and safe abstention under total blackout.
  Dataset revision and parent split: Heldout eval parents [984100, 984101, 984108, 984110, 984112] (forbid_training=true); disjoint distill_train parents [984504, 984506].
  Model/export revision: Frozen base 7dc723c + calibration a52fd0e9b106abe1fd365b623806644de684725c87555915fe491c435ce78060; Gemini Neon offline blind decisions 9c5fc8ad...
  Runtime digest and hardware: Pack 60b22ac, MuJoCo 4.0.1, Python 3.11.15, OpenCV 4.13.0, macOS arm64 CPU (0 GPU spend).
  Case/seed manifest: evaluation/gemini_phase_planner/protocol.json
  Completion, score and relevant failure counts: 8/18 (46.59) vs 6/18 (36.15) handcrafted vs 4/18 (25.55) baseline; 0 wrong-part touches; 0 protective stops; 8 upstream approach misses identical across arms.
  Full /act time, startup and memory: Max HTTP /act 0.8116 s/ep (total 6.9689 s / 18 eps, frozen replay excluding offline planner think time); memory unmeasured.
  Elapsed compute and cost estimate: ~6 min local Mac CPU, $0 cloud GPU cost.
  Compare with: Frozen 7dc723c baseline and DEX-10 verified_reacquire (c0e6445) on identical resets.
  Continue / stop / promote recommendation: Continue offline distillation — scale disjoint training parents (including upstream approach grounding for layouts like 984100/984112) and train an onboard multi-view phase verifier (wrist+left+right + gripper) so judging gets the same multi-view reobserve/retry/safe_hold gains offline inside /weights.

Dependencies changed: None
Exact blocker, if any: None
Next ready task: Scale disjoint distill_train parents and train a small onboard multi-view phase-verification student (or FLUX phase head) using strictly split-guarded records, then evaluate on the untouched heldout panel.
```
