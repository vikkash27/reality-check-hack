# Native Modal public practice pilot

RT-03 is owned by Vikkash. The one-shot pilot runs the participant pack's public `bolt_to_tray` case, seed 0, with the scaffold's explicit hold backend. A hold rollout tests the runner and HTTP contract. It supplies no FLUX performance evidence.

## Run

From the repository root, use the configured `vikkash27` Modal profile and the supplied Downloads pack and ZIP. The launcher verifies the archive SHA-256, `PUBLISHED_FROM` and the extracted files against the archive. It stages only archived engine, runner and checks files, the committed scaffold policy and manifest, the generated hold fixture and the worker. Local virtual environments, weights, credentials and additional files are excluded.

```sh
uv run --with modal==1.5.5 python infra/modal/pilot.py --cpu
```

Omit `--cpu` to spend **one new GPU allocation**. Each invocation creates a unique run directory under `.local/modal-pilots/`. Use `--pack`, `--archive` and `--output-root` to override local paths. The GPU mode requests one RTX PRO 6000 with a server-side 600-second timeout. CPU image builds precede allocation. Each sandbox requests four CPU cores and 12 GiB RAM. The launcher creates no schedule or deployment. The sandbox exits when its worker finishes.

The worker starts the amd64 v13 image's own `/opt/venv/bin/python -I -m rc_runtime` as UID/GID 10001. Engine dependencies come from the supplied frozen lock and occupy a separate directory. The engine and runner communicate over loopback. The worker checks all six 640×360 JPEGs and records their sizes and SHA-256 hashes. GPU mode requires an NVIDIA EGL context. CPU mode uses OSMesa. The runner uses three warmup calls, the 60-second team cumulative act budget and the 1,200-step ceiling.

Each run saves `launch.json`, `stdout.txt`, `stderr.txt` and, once the worker reports, `result.json`. The launch record identifies the pack, image digest, source, hold fixture, launcher, worker, Modal app and sandbox. A policy load failure still permits the independent engine probe and returns a nonzero exit. Memory samples cover the sandbox process namespace and device, at roughly one-second intervals. Summed process RSS can double-count shared pages.

## Execution differences from official Docker

This launcher uses a single Modal sandbox with blocked external networking. It overrides the image entrypoint to start three native processes and runs the policy under the submission UID. The policy uses the released interpreter, runtime and installed SDK. The sandbox shares resources, root filesystem and a loopback network across processes. The organiser's separate Docker containers, read-only-root hardening, mount checks, policy-specific resource limits and judged Docker launcher belong to the lead's separate official practice gate. The runner reports the published 90-second budget as a constant in its JSON even when invoked with the 60-second team gate. The recorded argv preserves the actual setting.

## Observed GPU run

[GPU result](evidence/rc-pilot-20261128-121655-1d944c03/result.json), [raw worker output](evidence/rc-pilot-20261128-121655-1d944c03/stdout.txt), [input identities](evidence/rc-pilot-20261128-121655-1d944c03/launch.json), [Modal resource usage](evidence/rc-pilot-20261128-121655-1d944c03/usage.json).

The single RTX PRO 6000 Blackwell Server Edition allocation used 4.001 GPU-seconds. The sandbox compute estimate is $0.00432 using the workspace's reported rates. The engine became ready in 2.005 s. An independent reset rendered and verified three current and three goal views in 0.082 s. The renderer identified NVIDIA, driver 620.70.06. Sampled peaks were 417 MiB of device memory and 1.61 GiB summed RSS.

The v13 runtime bound port 8080. UID 10001 then received `PermissionError: [Errno 13] Permission denied: '/weights/policy_config.json'`. The original pilot at commit `4d5d740586f5e87c2ed0c77867e0c3aedece4869` staged the fixture with mode 0600. Its GPU sandbox returned code 2 after the engine probe. No GPU episode or GPU act-latency measurement was produced. The launcher now sets the staged fixture to 0444.

## Corrected fixture verification

[CPU result](evidence/rc-pilot-20261128-121842-c27d1ce2/result.json), [runner stdout and service logs](evidence/rc-pilot-20261128-121842-c27d1ce2/stdout.txt), [input identities](evidence/rc-pilot-20261128-121842-c27d1ce2/launch.json), [Modal resource usage](evidence/rc-pilot-20261128-121842-c27d1ce2/usage.json).

A CPU-only sandbox ran the corrected fixture under UID 10001 in the same pinned v13 policy runtime. Policy readiness took 0.222 s. The public runner completed all 1,200 steps on seed 0 in 306.15 s wall time using software rendering. Its 75 timed act requests took 0.188 s cumulatively, with p50 of 2.5 ms and p95 of 3.0 ms. Three additional warmup calls took 0.53 s. Summed RSS peaked at 1.77 GiB. The runner exited 0 with a score of 0, no success, no clamps, no malformed actions and no failure code.

For the next independently allocated GPU evaluation, run the corrected launcher against this same case before using its timings as a comparison. Training, data-generation workers, checkpoint resume, learned performance and the official Docker gate remain separate workstreams.
