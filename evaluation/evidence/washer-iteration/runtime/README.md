# Four-start root-manifest and offline-runtime check

**Both experimental exports load, answer the organiser's HTTP protocol and pass the original cold self-test. Neither qualifies for release or hardware.** On the original development washer, the learned endpoint actor completed exactly the same physical trajectory through the SDK HTTP route as through its earlier direct-class evaluation. The separate direct-recovery fit never contacted the requested object on any of the four starts and stopped on all four.

| Development start | Endpoint actor | Cumulative HTTP /act | Direct recovery | Cumulative HTTP /act |
|---|---|---:|---|---:|
| Washer, 7792101 | Settled at step 190, score 101.59, contact step 74, 190.97 mm lift | 0.122 s | Left workspace-plane stop at 313 | 0.648 s |
| Named nut among bolt/washer, 7738911 | Step limit, no target contact | 0.580 s | 152.2 N force stop at 842 | 1.994 s |
| Public bolt tray, 918164 | 158.6 N force stop at 185 | 0.082 s | Right workspace-plane stop at 243 | 0.512 s |
| Public fixture, 918166 | Step limit, no target contact | 0.496 s | 153.8 N force stop at 194 | 0.551 s |

All unsuccessful entries scored zero. Across the four development starts, the endpoint actor peaked at 158.60 N, 4.42 kg·m/s and 32.62 W; recovery peaked at 153.82 N, 4.23 kg·m/s and 15.74 W. No request was malformed and the organiser runner reported no clamps. The actor washer's initial hash, terminal hash, full score and step count match the native reference. For each case both new exports saw identical start physics and six camera hashes, and their start physics match the original development control.

**Exact artifacts.** Endpoint actor `actor:LearnedActor`, tensor SHA-256 `d430b8fa594170dfb19e4a18110bc684815f7a264d69ea84aaa4c1d1c0b1dfbb`. The fixture contains its frozen two-file inference source and unchanged weights/config. Direct recovery `training.pure_vla.participant:PurePolicy`, tensor SHA-256 `3a0d10f0ad071333bebe3b8930aa5bede796fd1301ffdb402d0aeb4cafa45ec5`. The existing owner-prepared root and manifest were copied from the pure-vla worktree, paired with recovery-paired-600/recovery/model.pt from the 255d worktree. Neither source or tensor was edited. The private fixture, full file digests, run logs and qualified snapshots live under `.local/washer-iteration/runtime`. [Portable verification receipt including eight per-case journals](qualification.json)

**Offline check.** Two separate CPU-only Modal sandboxes ran the organiser's unmodified `scripts/selftest.py --weights /weights` on x86_64, Python 3.12.3, unprivileged UID 10001, with networking blocked and scratch as HOME/TMPDIR. Base image `ghcr.io/lucasucal/rc-policy@sha256:35798e9e7beb1bad67e375b3b8b6ad4173672dd4bd72c33e182bfba9ea3850f4`. The self-test script in both roots matches pack `b19c5a62c68c830ffa174b880e1d592a42abd9bc` byte-for-byte, SHA-256 `e079a54c1a25707cb2e4fa2048993d96959e63f47fdc3393adc4ff280785a906`. Both reported **16 passed, 0 skipped, ALL PASS**. Initial valid six-row acts took 101 ms for the endpoint actor and 52 ms for direct recovery. Both sandboxes allocated 2 CPUs, 4 GiB, no GPU. Elapsed sandbox times were 8.11 s and 12.28 s respectively. Python printed a nonfatal optional cmeel site-hook warning about an inaccessible path under /root. The required imports, actor load and self-tests succeeded; this test did not profile GPU inference or prove filesystem isolation beyond those sandbox settings.

**HTTP check.** A real Mac loopback HTTP policy server, native MuJoCo engine server and the unmodified organiser `run_episode` performed each repetition. The SDK imported the class named by the root manifest. There were three untimed warmup acts before the scored repetition. The runner enforced a 60-second cumulative /act ceiling including transport, 1,200 simulated steps, native workspace/joint/flange safety, and opt-in force/momentum/power protective stops. The only wrapper changes to the team's existing evaluation worker enable native termination and allow the HTTP policy process to use an installed Torch interpreter with a different ABI than the native renderer. No ground truth reaches a policy. The first harness attempts revealed a Python module-name collision, missing HTTP client path, and instrumentation masking the reset signature. These were corrected before any scored episode. These timed rollouts were on the Mac. The separate AMD64 cold checks establish offline protocol compatibility; they do not measure closed-loop timing on judging hardware.

**Evidence and replay.** Raw SDK request/response, engine and timing evidence is stored in `http-actor-v3/<case>/journal.jsonl.gz` and `http-recovery-v2/<case>/journal.jsonl.gz` under the ignored runtime folder. Each case also has a per-step physical journal, full runner receipt and `six-views-http.gif` rendered from those very same retained journal images. The cooled exports remain local; no upload or official submission was made. The sealed panel was never reopened. Parent data dependencies and exact checksums are recorded in the per-arm inputs, source-provenance and runtime logs.

## Reproduce

From the repository root, the original four development controls under `.local/release-2310/pure-dev-v1` and the two frozen local runtime fixtures are prerequisites. Run new trials under new labels. The wrapper picks the existing practice pack, SDK and native Python environments.

```sh
bash evaluation/evidence/washer-iteration/runtime/http.sh http-actor-repeat fixture
bash evaluation/evidence/washer-iteration/runtime/http.sh http-recovery-repeat recovery-fixture

/Users/vikkash/.local/pipx/venvs/modal/bin/python evaluation/evidence/washer-iteration/runtime/offline.py \
  .local/washer-iteration/runtime/fixture .local/washer-iteration/runtime/actor-cold-repeat

python3 evaluation/evidence/washer-iteration/runtime/receipts.py \
  .local/washer-iteration/runtime .local/washer-iteration/actor/dev-v1 \
  .local/washer-iteration/runtime/verified-qualification.json
```

The final command verifies the archived runs, each journal checksum, both pairs of four reset identities and the exact native-to-HTTP washer outcome without running simulation.
