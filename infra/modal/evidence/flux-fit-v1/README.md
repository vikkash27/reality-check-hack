# Fitted FLUX V1 offline model gate

The private fitted snapshot passed the real `make model-check WEIGHTS=/weights` target in the official AMD64 v13 policy image on an RTX PRO 6000. All ten organiser self-tests passed. The actual projection backend loaded in 44.8 seconds and produced 16 actions on its first observation in 17.766 seconds. A second process started the official HTTP runtime, loaded in 38.315 seconds and answered an actual `POST /act` in 17.663 seconds. An identical request returned the same action chunk. The formatter clipped one gripper value and zero joint values on that observation. This gate measures first-request latency and valid control output. It does not measure manipulation success or cumulative episode latency.

The policy process ran as UID/GID 10001 with blocked external networking, the private snapshot mounted read-only at `/weights` and all submitted source below `/submission`. The official runtime loaded the installed SDK and imported the archived FLUX source directly from the submission. External `PYTHONPATH` was absent. The unchanged image lacks GNU Make, so the test harness mounted the checksum-pinned Debian Make executable separately at `/audit/make`. The source package includes the unchanged organiser self-test, the project model-check commands and 17 focused policy tests. [Gate result](gate.json)

The private Modal volume is `reality-check-flux3-pilot`. Its snapshot directory is `exports/ur12e_projection/b1b3aa4421be4d4491ec9b34f041c62c4fcd7c43ef6c550b27a1a01665af3c7e`. The export copied and verified 22 regular payload files totalling 25,367,770,462 bytes and wrote a separate manifest. The model files remain in the private volume. [Snapshot manifest](snapshot_manifest.json) · [Source manifest](source_manifest.json)

## Reproduce

Run from a team checkout with the recorded commit, authenticated private Modal volume access, and a Git clone of the upstream BFL source. Supply a fresh local output directory per invocation. The stage command validates and reuses a matching existing immutable export.

```sh
python -m infra.modal.check_flux_fit stage --output .local/flux-check/stage
python -m infra.modal.check_flux_fit preflight --revision b6e55cbbca09eab346ba4ea947afa1b0a1194b74 --upstream /path/to/flux-action --output .local/flux-check/cpu
python -m infra.modal.check_flux_fit gate --timeout 519 --revision b6e55cbbca09eab346ba4ea947afa1b0a1194b74 --upstream /path/to/flux-action --output .local/flux-check/gpu
```

To build the reusable source directory on its own, run the following command. It archives exact Git objects, includes upstream LICENSE and NOTICE, and excludes weights and development SDK copies.

```sh
python -m training.package_flux_fit source --revision b6e55cbbca09eab346ba4ea947afa1b0a1194b74 --upstream /path/to/flux-action --dest .local/flux-source
```
