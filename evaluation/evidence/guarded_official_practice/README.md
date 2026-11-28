# Guarded candidate on the official public quick bank

The guarded candidate succeeded on **8/8 episodes** and scored **86.43** on the participant practice launcher. The tray mean was **97.22** and the fixture mean was **75.64**. The local ARM64 image passed the model contract self-test with the pinned calibration.

| Task | Seed | Result | Points | Steps | Calls | HTTP total (s) | p95 (ms) | Wall (s) | Precision limit |
|---|---:|---|---:|---:|---:|---:|---:|---:|---|
| Tray, bolt | 0 | Success | 99.34 | 222 | 37 | 0.161 | 13.8 | 56.00 | — |
| Tray, washer | 1 | Success | 95.10 | 298 | 49 | 0.255 | 15.9 | 77.93 | — |
| Tray, bolt | 2 | Success | 99.67 | 217 | 37 | 0.196 | 14.0 | 51.92 | — |
| Tray, washer | 3 | Success | 94.76 | 305 | 50 | 0.267 | 15.6 | 70.65 | — |
| Fixture | 0 | Success | 80.97 | 716 | 108 | 0.588 | 14.2 | 175.44 | nut_m30 height |
| Fixture | 1 | Success | 74.52 | 1,182 | 178 | 0.877 | 21.6 | 336.66 | nut_m30 position |
| Fixture | 2 | Success | 74.69 | 788 | 115 | 0.565 | 16.7 | 186.71 | nut_m30 position |
| Fixture | 3 | Success | 72.38 | 1,026 | 160 | 1.042 | 27.1 | 274.76 | nut_m30 position |

The runner recorded **734** scored HTTP calls. Median latency was **2.3 ms**, p95 was **19.4 ms**, and the slowest call took **56.0 ms**. The largest sum of delivered request times in the per-episode JSON was **1.042 s** of the enforced 60 s. The launcher’s outer HTTP timer reported a maximum of **1.1 s** per episode. The runner recorded 0 held steps, 0 clamp events and 0 safety notices. Per-episode p50, p95, hold reasons, clamp categories and safety peaks are in the [official report](practice-report.json). The [launcher log](launcher.txt) contains the safety notices and full resource summary.

Policy readiness took 0.64 s and 3 warmup actions took 0.71 s. The launcher ran from 2026-11-28T15:14:39Z to 2026-11-28T15:35:18Z, a wall time of 20 min 39 s. The dedicated engine was released at 15:35:24 UTC. The launcher could not read the container cgroup, so peak memory is unavailable. A separate read-only Python process briefly inspected the calibration arrays during the first tray case. The run used local compute and incurred no Modal charges.

## Interpretation

This verifies packaging and closed-loop execution on the two public tasks and these eight known seeds. The scorer measured safety limits with enforcement disabled, as advertised by the engine. Nut height limited fixture seed 0, and nut position limited the other three. Fixture seed 1 used 1,182 of the available 1,200 steps. The quick bank supplies development evidence. Generalisation, official leaderboard rank, AMD64 GPU resource use and the team’s promotion decision require separate evidence. The candidate stayed frozen throughout this run. The final bank and official submission slot were unused.

Integration handoff for Vikkash Sureshkumar, task `guarded-official-practice`, core lane. The change contains evaluation evidence only. Baseline scaffold checks completed with 218 tests and 40 skips. The guarded model [self-test](selftest.txt), [source, weight and image hashes](provenance.json), and [terminal journal records, timings and state chains](journal-summary.json) identify the tested artifact and its outcomes.

## Verification method

The input was team commit `2637ee875d63eb2c7878e96d3536b3ec94a93b4d`. The guarded exporter staged `fixture.guarded:GuardedFixturePolicy` and verified Kazy's code revision `4437ceb9dcab7be8e8e52ee15bed89dd37d857a3` and all five files in model revision `ab823f483316f619f091c7a2201249b8ef1f5127`. The calibration file's SHA-256 was `a52fd0e9b106abe1fd365b623806644de684725c87555915fe491c435ce78060`. The runner used local weights, so its HF provenance fields are null.

The official participant launcher started the policy on its internal Docker network as UID 10001 with a read-only root and read-only `/weights` and `/submission` mounts. Its 35 Python files for practice, checks and the runner matched the imported pack. The independent engine exposed zero host ports and advertised schema 3, MuJoCo 4.0.1, OSMesa rendering and `engine-v2`. Practice ran on the Apple M4 Pro's ARM64 Docker Desktop VM with CPU rendering. The runner verified v13 ARM64 platform digest `sha256:44c732f59be0be553e9ed6a1b2094f01d6065a0394280f4b6038f02816a40375`.

The official script inside the candidate was byte-identical to the participant pack's self-test. It ran offline in the same pinned platform image with the actual calibration. All 10 checks passed, including a six-action response from the guarded entry point. The official launcher separately accepted the code and snapshot. Its file-header check warned that it could not inspect the NPZ dtype. Direct inspection found three float64 calibration arrays holding 9, 6, and 8 numbers.

The pack's default full horizon is 1,200 physics steps. The launcher received no shortened horizon. The team's 60-second cumulative HTTP budget was enforced per episode. The report's `act_budget_s: 90` is the pack's constant for judging. For each episode, the evidence check matched the report to the journal's task, seed, terminal engine score and success, counted applied steps and delivered HTTP calls, and recomputed the SHA-256 chain over every applied physics state.

## Reproduction

In a clean worktree at the input commit, make the verified Kazy cache available at `.local/releases/kazy`. Use a new output directory for each run. The following commands assume Bash, the same locally available Docker images, and a fresh dedicated public engine on Docker's bridge network. `RUN` is an absolute path in a directory shared with Docker Desktop. `WEIGHTS` is the absolute path of the pinned release's `weights` directory.

```bash
python -m evaluation.challengers.fixture.export "$RUN/candidate" --guarded
git init -q "$RUN/candidate"
git -C "$RUN/candidate" add -A
GIT_AUTHOR_DATE=2000-01-01T00:00:00Z GIT_COMMITTER_DATE=2000-01-01T00:00:00Z \
  git -C "$RUN/candidate" -c user.name=RealityCheck -c user.email=practice@localhost \
  commit -qm 'Guarded fixture export from 2637ee875d63eb2c7878e96d3536b3ec94a93b4d'
git -C "$RUN/candidate" checkout -q --detach
POLICY=ghcr.io/lucasucal/rc-policy@sha256:44c732f59be0be553e9ed6a1b2094f01d6065a0394280f4b6038f02816a40375
docker run --rm --network none --tmpfs /scratch:rw,mode=1777 -e TMPDIR=/scratch \
  -v "$RUN/candidate:/submission:ro" -v "${WEIGHTS}:/weights:ro" -w /submission \
  --entrypoint python "$POLICY" scripts/selftest.py --weights /weights
ENGINE=$(docker run -d reality-check-local-engine@sha256:8a37728ec03fb665808232083e397a79e91b0c4d7f7ae9b1ac86ac9456cc3732)
trap 'docker rm -f "$ENGINE" >/dev/null' EXIT
ENGINE_IP=$(docker inspect --format '{{.NetworkSettings.Networks.bridge.IPAddress}}' "$ENGINE")
docker run --rm --network host -v /var/run/docker.sock:/var/run/docker.sock \
  -v "${RUN}:${RUN}" -v "${WEIGHTS}:${WEIGHTS}:ro" \
  -e GIT_CONFIG_COUNT=1 -e GIT_CONFIG_KEY_0=safe.directory -e "GIT_CONFIG_VALUE_0=$RUN/candidate" \
  rc-practice-host@sha256:d23a15a138fd2bf33f03436b509a15ae17636d91a0a70e257dd6f7dc2f41b820 \
  --repo "$RUN/candidate" --work-dir "$RUN/work" --weights-dir "$WEIGHTS" \
  --release /pack/runtime/release.json --gpus none --judged --scenario-seconds 60 \
  --tasks bolt_to_tray,bolt_and_nut_to_fixture --seeds 0-3 \
  --engine "http://${ENGINE_IP}:8090" --journal-dir "$RUN/journals" \
  > "$RUN/report.json" 2> "$RUN/practice.log"
```

Candidate export commit `32a3e5ce1e0fdbc3ffb63619f32ac93204b988cc` has Git tree `f2ed3b1c20c8facc6846a7723b0e47c54e6ed21a`. The runner's mounted submission tree digest was `sha256:e4888315279ee5e593ce67064bb4c395e49f765918e7c3f9e219f706e829069a`. The absolute arguments of the measured run and both engine and launcher image digests are in [provenance.json](provenance.json).
