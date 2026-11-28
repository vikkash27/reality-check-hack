# CombinedPolicy on the organiser's AMD64 practice runtime

RT-03 · Vikkash Sureshkumar · Core runtime and evaluation · 28 November 2026

## Results

Both public seed-0 episodes reached the engine's success condition before the 1,200-step ceiling. The practice runner recorded zero clamps, holds, safety notices or failure codes. Fixture precision was limited by the M30 nut position.

| Public task | Score | Quality | Steps | Timed calls | Total HTTP act | p50 / p95 | CLI wall time |
|---|---:|---:|---:|---:|---:|---:|---:|
| [Bolt to tray](run/bolt_to_tray.json) | 94.7143 | 1.0000 | 306 | 51 | 0.172 s | 2.9 / 3.9 ms | 4.193 s |
| [Bolt and nut to fixture](run/bolt_and_nut_to_fixture.json) | 75.4045 | 0.4341 | 716 | 108 | 0.768 s | 2.8 / 22.5 ms | 9.759 s |

Policy start to readiness took 0.435 s for tray and 0.434 s for fixture. Sampled peak summed process RSS was 1.85 GiB and 1.63 GiB respectively, including engine and runner. Device usage peaked at 419 and 421 MiB. The harness submitted the two sandbox requests concurrently. Modal placed them at different times, and their measured episode windows did not overlap.

The initial two sandboxes passed the self-test, then the runtime exited with code 74 on an unwritable scratch CUDA cache. The replacement runs assigned scratch ownership to the submission user and used a separate engine CUDA cache. Both replacements used identical candidate and calibration bytes. Modal confirmed all four allocations finished. Total metered GPU time was 29.693 seconds. Sandbox compute at the workspace's hourly rates was approximately **$0.03205 USD**, including $0.00432 for the startup attempts. This estimate covers GPU, CPU and memory usage. [Initial attempts and cost](startup_attempt/usage.json) · [Completed cases and cost](run/usage.json)

Both initial physics digests matched the respective seed-0 resets in the existing [paired bank](../paired_policy_bank/episodes.json). That earlier bank called the policy directly. The two HTTP cases here establish AMD64 compatibility and public seed-0 success. Further selection requires paired completion and precision results across additional seeds with the same runner.

## Frozen inputs

The candidate comes from team commit `c30e5172294a2f3a14319cd096f0668f50b4fcef`, Kazy code `4437ceb9dcab7be8e8e52ee15bed89dd37d857a3` and Kazy model revision `ab823f483316f619f091c7a2201249b8ef1f5127`. The calibration NPZ SHA-256 is `a52fd0e9b106abe1fd365b623806644de684725c87555915fe491c435ce78060`. Each sandbox hashed the entire mounted submission and all five snapshot files before loading the policy. The hashes matched [the frozen file manifest](run/inputs.json).

The organiser's v13 Linux AMD64 manifest digest is `sha256:35798e9e7beb1bad67e375b3b8b6ad4173672dd4bd72c33e182bfba9ea3850f4`. A separate registry check hashed the raw OCI manifest and configuration, verified the config descriptor and read its operating system and architecture. The probes independently reported Linux x86_64, Python 3.12.3 and an NVIDIA RTX PRO 6000 Blackwell Server Edition for EGL rendering. The policy uses CPU inference. [Registry verification](run/registry.json) · [Image and participant-pack provenance](run/launch.json)

## Test boundary

Each sandbox ran the pack's byte-identical self-test against `/weights`. All ten checks passed with the actual export. The v13 loader resolved `combined.policy:CombinedPolicy` and the runtime returned ready with schema 3, contract v0. The unmodified pack practice CLI made three untimed warmup requests and timed the remaining HTTP requests to the policy. Each task had its own engine, policy process, scratch directory and sandbox.

Both cases used the runner's default public reset, three cameras, seed 0 and a 1,200-step horizon. The team configured a 60-second cumulative HTTP act budget. The runner's JSON includes a static 90-second contest budget. The runner argv in each case records the effective 60-second limit. Both reset and final state-chain hashes come from the actual scored episode's journal. The probe expanded the packed reset physics before hashing it and verified the state-chain digest and applied-step count against the journal end. The case records include current and goal JPEG hashes for each camera and a digest of the full transient journal.

The pack's native runner, MuJoCo 4.0.1 engine, installed SDK and v13 HTTP policy server executed together over sandbox loopback. The harness used the existing Modal engine image derived from the pinned policy image, with locked engine dependencies on a separate import path. It started the policy under UID/GID 10001. The processes shared a filesystem, network namespace and resource limits. The organiser's Docker launcher, isolated containers, read-only-root enforcement, dashboard acceptance and hidden or final banks remain outside this check.

## Reproduction

Verify the evidence locally from this checkout.

```sh
python3 evaluation/evidence/combined_amd64/verify.py
```

To reproduce the measured run, use an isolated repository checkout at the frozen source revision with these evidence scripts available. Supply a local Kazy cache from `evaluation.kazy_release.prepare`, the original participant archive and its extracted tree. Run with the authenticated Modal Python interpreter and a fresh output path. This command allocates up to two renderer sandboxes, each capped at 660 seconds.

```sh
python evaluation/evidence/combined_amd64/launch.py /tmp/combined-amd64-repeat \
  --release-cache /path/to/kazy-cache \
  --archive /path/to/reality-check-contestant-pack.zip \
  --pack /path/to/reality-check-practice
python evaluation/evidence/combined_amd64/usage.py /tmp/combined-amd64-repeat
```
