# Offline planner and skill executor

The hybrid selects a typed skill plan once per episode. Its participant entrypoint is `hybrid.policy:HybridPolicy` in the exported directory. Its runtime inputs are the instruction, current and goal camera JPEGs, and proprioception. The default planner is a deterministic instruction grammar. In local evaluation, it can instead execute a recorded model prediction for the exact instruction.

Bolt-to-tray delegates to Kazy's VisionIK. Washer-to-tray delegates to the camera-guided washer controller. Both verify gripper occupancy at the lift waypoint and can retry. Measured gripper opening after release is a diagnostic. Ground-truth placement and hold come from the outside scorer. The fixture parser recognises both placements, but no eligible public-observation fixture executor is available. Unknown plans, a changed goal or instruction during an episode, missing replay entries, or an unsupported skill cause zero joint increments with the last gripper command. All three goal views participate in invalidation. The policy caches duplicate steps.

## Recorded model comparison

Both model prediction files were evaluated independently on the same public MuJoCo seeds. Each model supplied a text plan before simulation. The policy matched it to the instruction, checked the selected object and seat against its grammar, and ran the selected camera controller. Offline model generation time is excluded. No hosted or local LLM inference runs inside this candidate. The replay bridge omits cases requiring a benchmark scene description.

| Public seed | Part | Astra score | Neon score | Steps | Outcome |
|---|---|---:|---:|---:|---|
| 4 | Bolt | 98.83 | 98.83 | 230 | Completed at full precision |
| 10005 | Washer | 94.76 | 94.76 | 305 | Completed at full precision |
| 10009 | Washer | 4.01 | 4.01 | 1,200 | Partial credit |

Every action digest matches between model files and matches the previously recorded single-skill controller. The washer seeds share the instruction “Place the washer in the tray.” Seed 10009 illustrates a physical execution failure despite correct planner output. The final public observation after release can be absent when the engine ends during a chunk. See the [Astra report](evidence/astra.json), [Neon report](evidence/neon.json) and [single-skill evidence](../washer_tray/evidence.json).

The native evaluator parses the participant action, advances each physics step, and renders public observations at policy decisions under the stock 1,200-step limit. Native policy-call time excludes HTTP/transport. The isolated exported candidate passed 10/10 official contract checks with actual calibration in the pinned ARM64 v13 image. [Self-test log](evidence/arm64-selftest.txt)

## Reproduce on the Mac

Run from the repository root with the native engine and OpenCV dependencies used by the playground. The cached Kazy release must be present at its verified code and weight revisions. Supply new output paths for each run.

```sh
export PYTHONPATH=".:rc_sdk:.local/playground/cv413"
ENGINE_PYTHON="$HOME/Downloads/reality-check-practice/engine/.venv/bin/python"
"$ENGINE_PYTHON" -m evaluation.challengers.hybrid.rollout \
  --prompt evaluation/bench_site/data/planner-packet.json \
  --predictions evaluation/evidence/planners/neon.json \
  --seeds 10005 4 10009 --out /tmp/neon-hybrid-run.json
```

Select `astra.json` in the same directory to replay Astra's predictions. Omit both prompt and predictions for the rule planner. Add `--journal-dir /tmp/hybrid-journals` to write Rerun-compatible native decision records with real camera frames and actions. These include each applied joint command and CPU policy timing. Observations between policy decisions and HTTP transport are unavailable in this protocol.

```sh
python3 -m evaluation.challengers.hybrid.export /tmp/hybrid-policy-source
PYTHONPATH=.:rc_sdk python3 -m unittest discover -s tests -p test_hybrid_policy.py -v
```

The export contains the participant manifest, unmodified upstream modules, hybrid package, attribution and official self-test. Mount the verified calibration snapshot at `/weights`. For a local model-plan replay set `RC_HYBRID_PLAN_REPLAY` to an absolute path to a JSON mapping, for example `{"Place the washer in the tray.":{"skills":["washer_to_tray"]}}`. The source directory alone contains no weights.

## Handoff

EVAL-03, base `f962407d3bb897836445c9e8fda7f00cd93a7184`. Core-owned evaluation prototype. Calibration revision `ab823f483316f619f091c7a2201249b8ef1f5127`, upstream release `4437ceb9dcab7be8e8e52ee15bed89dd37d857a3`. No new dependencies. Keep the submitted champion pending broader paired evidence, held-out physical skills, and an intended-runtime practice run.
