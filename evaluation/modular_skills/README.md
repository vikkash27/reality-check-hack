# Frozen modular skills candidate

EVAL-MOD-01 freezes the latest classical participant export at `c11228afb56e525935cc41873a57bb8172a947c1`, retaining kit-choice, general-goal and colour-transfer routing. The only participant modification raises washer release/open palm heights from 181 to 220 mm. Its checksum-guarded installer rejects any unsupported washer source. The participant export contains neither these evaluators nor the capability/evidence manifests.

The previous 7dc723c experiment completed 10/13 matched public tray starts before the patch and 12/13 after it. Those are native diagnostic results, not fresh measurements of c11228af. Latest and prior washer/rim/tray-routing source bytes are identical. The three files changed upstream add spatial nut-to-tray grounding. Both model snapshots have identical runtime `calibration.npz` and `config.json` hashes. The newer model revision changes documentation/provenance, so pin the full newer snapshot for release.

`capabilities.json` distinguishes implemented routes from missing goal families. Explicit-size nut-to-tray helper code exists upstream but is not wired into its policy; this export does not claim it as a new skill. Washer-over-hole, standing-tray, bolt-through-washer and washer-on-bolt remain unsupported. Some unsupported instructions can still fall through to generic legacy motion, so nonzero action is not evidence of support.

## Export

Run from the team checkout with its Git object database. Choose fresh destinations.

```sh
python -m evaluation.modular_skills.export /tmp/modular-baseline --baseline
python -m evaluation.modular_skills.export /tmp/modular-candidate
python -m unittest evaluation.modular_skills.test_export evaluation.modular_skills.test_benchmark evaluation.challengers.washer_tray.test_release_height -v
```

Each export has a sibling `.manifest.json` with every participant file hash, entry point, model revision and capability limitations. `frozen_manifest.json` records the prepared candidate. The exporter also accepts `--revision 7dc723c6ce81fac35d72a179f6be42bc5663d0c3` to reconstruct the prior source for diagnostic comparisons.

## Full physics benchmark

Use separate Python processes for each export. Use the official SDK installed in the environment; with this repository's nested SDK source layout add `rc_sdk` to `PYTHONPATH`. Native macOS additionally needs an accessible rendering context. The sandbox currently returns `CGLError: invalid CoreGraphics connection`, so fresh runtime evidence is pending a parent-owned cloud run.

```sh
python -m evaluation.modular_skills.benchmark \
  --policy /tmp/modular-candidate --weights /absolute/pinned-model-snapshot \
  --engine /absolute/reality-check-practice/engine \
  --task bolt_to_tray --task bolt_and_nut_to_fixture \
  --seeds 10009 4 --out /tmp/modular-candidate-public.json \
  --annotations-dir /tmp/modular-candidate-private-annotations

python -m evaluation.modular_skills.benchmark \
  --policy /tmp/modular-candidate --weights /absolute/pinned-model-snapshot \
  --engine /absolute/reality-check-practice/engine \
  --task-pack /absolute/evaluator-task-pack-directory \
  --task YOUR_AUTHORED_TASK --seeds 900000 900001 \
  --out /tmp/modular-authored.json
```

The runner uses a fresh policy instance per episode and the full 1,200-step horizon by default, checks the numeric calibration hashes, and runs every engine physics action until terminal success/stop/horizon. Reports include initial/final physics hashes, six individual reset JPEG hashes and their aggregate, requested-response/applied-action/physics chains, first-met physics steps, phase durations, score transitions and terminal safety results. Requested schema clamps and engine joint clamps are counted separately. Phase durations and terminal chunk accounting have a focused fake-engine regression test.

Packs, seeds, scorer output and optional per-step poses remain evaluator-only. The participant receives an allowlisted wire packet with instruction, current and goal RGB, proprioception, schema/step and a constant anonymous episode ID. Task IDs, seed and any additional metadata are removed. Outputs, packs and annotation directories are rejected if placed inside the participant tree. JSON reports and optional annotations are diagnostic evaluator artifacts; do not copy them into a submission.

Compare paired rows only when initial physics, all six reset JPEG hashes and instruction match. Custom packs are authored diagnostics, not official hidden-task results. Timings cover in-process `act`; HTTP, startup, peak memory, offline AMD64 self-test and intended-runtime closed-loop checks are separate release gates. No submission or deployment is performed here.

## Verification

Seven focused tests passed using the native engine Python 3.11.15: immutable baseline/single-file composition, identical prior/latest tray skill source, incorrect-weight rejection, metadata stripping, six-view hashing, terminal physics substep accounting, installer idempotence and drift rejection. Existing legacy washer routing tests require the older `.local/releases/kazy` checkout, absent in the shadow workspace; their initial invocation failed at that dependency before tests ran. No fresh physical outcome or full official self-test is claimed.
