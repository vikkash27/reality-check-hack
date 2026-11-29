# D — MOD-HARNESS

Task MOD-HARNESS. Human owner Vikkash. CORE. Input a5d812c247e9dd159aba339d7578d69693b02e86. Branch eval/mod-coverage-harness. Own evaluation/modular_skills and this lane file.

## Acceptance

Run the native pinned organiser engine under enforced safety on the 71 authored tasks with each of the same eight reserved seeds, 900000–900007, at the full 1,200-step cap. Preserve every result and compare expert snapshots on identical resets. Report precision on successful episodes and steps on rollouts with denominators. Offline experts use simulator truth. Entrant exports see only the allowed rendered observation in an isolated Python process. Evidence, CLI and provenance live under evaluation/modular_skills.

## Current status

Source read and branch created. The prior test modules fail to import the missing evaluation.challengers.washer_tray.release_height at the input revision. Building the coverage runner with its own source fingerprinting. Native first-pass baseline uses ExistingTeachers. The full matrix uses the widened eval profile defined by the authored task pack.

## Baseline and public gate

The preliminary native full matrix finished 568/568 with 26 successes, 61 protective stops, 481 unsupported and zero runtime errors. Supported success was 26/87. The full provenance-bearing rerun uses the completed harness. Preliminary raw evidence is /private/tmp/rc-d-coverage/first_pass.jsonl.

Pinned pack defaults verified as bolt_to_tray and bolt_and_nut_to_fixture. Public acceptance uses the public variation profile and reserved seeds 900000–900003 on both tasks. Even tray seeds select M30×100 bolt and odd seeds select M33 washer. Each of the eight cases must succeed with organiser precision >=0.90 and fewer than 400 applied steps. Native three-view rendering works with the approved macOS rendering context. Replay, policy transport and offline expert modes remain independently identifiable in the reports.

Public observation-only baseline c11228af with the pinned calibration completed 5/8. Two cases pass the full gate. M30 tray finished in 296 and 194 steps at precision 1.0. M33 washer 900001 stopped on TCP force at 184 steps and 900003 hit the 1,200-step limit. Fixture 900000 hit the step limit. Remaining fixture repetitions finished in 808, 692, 1,031 steps at precision 0.9173, 0.6317, 0.4428. Raw evidence /private/tmp/rc-d-coverage/public-baseline-v2. The matched washer release patch and truth expert 9e82621 are running locally. Initial entrant run with the engine-only interpreter exposed missing OpenCV on all eight cases. Using the existing local entrant interpreter with OpenCV 4.13 resolved it.

## Improved observation-only reference, 01:07 GMT

The audited one-file washer release clearance patch beats the prior paired observation-only reference. Completion rises from 5/8 to 6/8, full target attainment rises from 2/8 to 3/8 and the eight-repeat mean local organiser score rises from 55.284322 to 67.424279. All eight initial states, six reset images, rooms and instructions match. No clamping, held steps or runtime errors. The only changed outcome was M33 washer seed 900001, from TCP-force stop at 184 steps and 3.5152 points to success at 203 steps, precision 1.0 and 100.6348 points. This panel supports early packaging consideration, with the official runtime checks still due. The public target gate remains open.

| Public task and seed | Baseline | Washer clearance | Delta |
| --- | --- | --- | --- |
| Tray 900000 | 296 steps, Q1 | 296 steps, Q1 | 0 |
| Tray 900001 | 184 steps, TCP-force stop | 203 steps, Q1 | Failure to success, +97.1196 points |
| Tray 900002 | 194 steps, Q1 | 194 steps, Q1 | 0 |
| Tray 900003 | 1,200-step limit | 1,200-step limit | 0 |
| Fixture 900000 | 1,200-step limit | 1,200-step limit | 0 |
| Fixture 900001 | 808 steps, Q0.9173 | 808 steps, Q0.9173 | 0 |
| Fixture 900002 | 692 steps, Q0.6317 | 692 steps, Q0.6317 | 0 |
| Fixture 900003 | 1,031 steps, Q0.4428 | 1,031 steps, Q0.4428 | 0 |

The candidate export is /private/tmp/rc-skills-v2-candidate, composed by the existing exporter from c11228afb56e525935cc41873a57bb8172a947c1 and the 0.220 m washer release change. Its controller fingerprint is 1f9f3aaf1df5f92f5d4b653816b02ec987b62b8d5a2ebec442afa9b12a5ff4f4. The changed washer.py is SHA256 47dd03b679e81f347d81bf63c40ea074d4387ebf48e7750a8f89367ce50fc37c. Model snapshot revision 3aa6a607cc642162ffb4c6c0946070bb4abf1fed. Exact per-file hashes and per-repeat rows are in evaluation/modular_skills/evidence/public-classical-20261129/.

## Authored observation-only throughput

Full authored baseline launched locally with two render workers, frozen c11228af and pinned calibration. Live evidence /private/tmp/rc-d-coverage/authored-policy-baseline. The measured public eight-case reference took 44.2 wall seconds with one worker. Initial projection for 568 cases at two workers is about 26 minutes before accounting for the broader task mix and local resource sharing. The first completed authored tranche will update it. No cloud CPU allocation requested yet.

## Source-only release and official self-test

Local release ref release/modular-baseline-20261129 resolves to 753637115dd28c9a50d810723d1a7d83cf37e991, parent c11228af and tree 3de8b7f4c47aa5b9cb10dfa14ba6dc4704aa2fb4. Its archive matches all 50 files of the winning export and its receipt. Only washer.py changes. Coordinator owns push and dashboard actions.

The exact mounted export passed ten official self-test checks and emitted ALL PASS with the organiser's v13 ARM64 image digest sha256:44c732f59be0be553e9ed6a1b2094f01d6065a0394280f4b6038f02816a40375, network disabled and source/weights read-only. The pinned organiser script matches the contestant pack byte-for-byte. The bundled runtime selfcheck also passed. The official AMD64 platform digest was absent from the local Docker cache. The full release receipt and self-test logs are in evaluation/modular_skills/evidence/public-classical-20261129/washer-clearance/.

Verified downloads of calibration.npz and config.json from vikkash27/reality-check-adaptive-policy at 3aa6a607cc642162ffb4c6c0946070bb4abf1fed matched the read-only files mounted from /Users/vikkash/.codex/worktrees/modular-integration/reality-check-hack/.local/modular-restart/weights.

## Complete offline truth evidence

All 568 reset pairs matched. ExistingTeachers completed 26/568 overall and 26/87 supported, with 481 unsupported and 61 protective stops. The 9e82621 expert completed 85/568 overall and 85/253 supported, with 315 unsupported, 162 protective stops and six other failed rollouts. Both had zero runtime errors. The candidate retained all 26 previous successes and gained 59 from previously unsupported cases. Mean precision on shared successes was unchanged. Mean applied steps on the 26 shared successes rose by 8.5 steps. Full rows, per-task precision and steps denominators, and matched transitions are in evaluation/modular_skills/evidence/truth-coverage-20261129/.

The coverage manifest assigns 51 training combinations (408 cases) and 20 held-out combinations (160 cases). On training combinations, success changed from 26/408 (26/62 supported, mean precision 0.889457 over 26, mean 354.5 steps over 26) to 80/408 (80/181 supported, mean precision 0.790498 over 80, mean 521.075 steps over 80). On held-out combinations, success changed from 0/160 (0/25 supported) to 5/160 (5/72 supported, mean precision 0.544892 and mean 940.6 steps, both over five). Intermediate matched 56-case runs reported 21 successes at 6ec2f2b and 24 at a42d0ff. Every intermediate case was a training combination. The truth score is offline data-generation evidence.

## Authored entrant run at 01:09:31 GMT

The observation-only c11228af full authored baseline has completed 68/568. Session 89004, PID 90711. Completion journal /private/tmp/rc-d-coverage/authored-policy-baseline/episodes.jsonl. Progress tail -20 /private/tmp/rc-d-coverage/authored-policy-baseline.log. Read summary.json in that directory on completion. Initial authored throughput projects about 23 minutes total with two render workers. Leave it running. The paired 71-task results for learned entrants must use the same seeds and report the 51 training/20 held-out task combination metrics separately. Compare learned entrants against the promoted observation-only source, using their actual mounted checkpoints.
