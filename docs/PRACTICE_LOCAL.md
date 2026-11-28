# Run the official practice environment

Source: [official practice guide](competition/contestants/PRACTICE.md). The image-based path requires Git, uv and Docker. Representative FLUX testing needs a compatible GPU host.

## 1. Import and prepare

From the team repository:

```sh
make pack PACK_ZIP=/absolute/path/to/reality-check-contestant-pack.zip
cd .local/contestant-pack/runner
uv sync --group practice
```

Return to the team repository root. Commit your policy before practice: the official launcher evaluates a Git commit.

## 2. Start the engine on a Linux NVIDIA GPU host

```sh
docker build -t rc-engine:dev .local/contestant-pack/engine
docker run -d --rm --name rc-engine -p 127.0.0.1:8090:8090 \
  --gpus all -e MUJOCO_GL=egl -e NVIDIA_DRIVER_CAPABILITIES=all rc-engine:dev
```

For CPU rendering omit `--gpus all` and both GPU environment flags. CPU results are not representative of final inference throughput.

## 3. Run a policy snapshot

Contract-only full-flow check:

```sh
make smoke-weights
make practice WEIGHTS=.local/weights/contract-smoke PRACTICE_ARGS="--seeds 0-1 --gpus none"
```

Trained export:

```sh
make practice WEIGHTS=/absolute/path/to/export
```

The wrapper defaults to `--judged --scenario-seconds 60`. This is the cumulative request-time budget, separate from 60 simulated seconds. The current pack documents 90 seconds; the stricter gate covers the earlier dashboard discrepancy.

Print the command without running it:

```sh
python3 tools/practice.py --weights /absolute/path/to/export --dry-run
```

## Native macOS development

Start the public engine:

```sh
cd .local/contestant-pack/engine
uv sync
MUJOCO_GL=cgl .venv/bin/python -m rc_engine
```

In another terminal at the team repository root, run `make smoke-weights` then `make serve`. In a third terminal:

```sh
cd .local/contestant-pack/runner
uv run python -m rc_runner.practice \
  --engine http://127.0.0.1:8090 --policy http://127.0.0.1:8080 \
  --tasks bolt_to_tray,bolt_and_nut_to_fixture --seeds 0-1 \
  --judged --scenario-seconds 60 --ready-timeout 1800
```

Native development does not reproduce the offline image sandbox. Judging uses amd64 RTX PRO 6000; Spark uses arm64. Validate the final snapshot in the pinned image on the target architecture.

## Modal

The runtime owner implements launchers under `infra/modal/`. Use the digest in `docs/competition/runtime/release.json`. Do not assume nested Docker in a GPU worker. Native engine/policy/runner processes need a separate exact-image release check. This scaffold launches no cloud jobs.

## Docker Desktop on Apple silicon

From the team checkout, start Docker Desktop and run the following. The engine builds from the imported participant pack, listens on loopback port 18091, and reports ready before Make returns. This uses local CPU compute. Each local practice run is independent of the team's EngineExchange cooldown.

```sh
make pack PACK_ZIP="$HOME/Downloads/reality-check-contestant-pack.zip"
make local-engine
curl -fsS http://127.0.0.1:18091/readyz
```

To test the live API with Playwright, run `uv run tools/check_engine_playwright.py`. It checks health, readiness and the task catalog, then decodes all six public goal JPEGs and verifies their dimensions and checksums. It uses HTTP GETs, so it can run while a teammate is using the engine. Episodes share engine state; run only one rollout at a time per engine.

Run a 16-step check from a clean checkout to verify the policy server, simulator and scorer together:

```sh
make smoke-weights
tools/practice_desktop.sh .local/weights/contract-smoke \
  --engine http://127.0.0.1:18091 --seeds 0 --max-steps 16
```

For a full run of the camera/IK practice candidate, pin the source commit and select the directory containing its manifest. The controller has no learned parameters. The official practice checks require a nonempty snapshot, so mount the [model card](../evaluation/fixtures/vision_ik_snapshot/README.md) as the snapshot's sole file:

```sh
tools/practice_desktop.sh evaluation/fixtures/vision_ik_snapshot \
  --policy-revision 9e4192158ff564f372e09e57379057ffc400d86c \
  --policy-subdir evaluation/challengers/vision_ik \
  --engine http://127.0.0.1:18091 \
  --tasks bolt_to_tray,bolt_and_nut_to_fixture --seeds 0
```

For Kazy's release, pass `--policy-repo /path/to/checkout --policy-revision COMMIT`. Omit `--policy-subdir` when the manifest is already at the root, and supply the weights directory that belongs to that candidate. The launcher stages committed files in an independent Git checkout. The Docker Desktop helper runs the official launcher inside Docker's Linux VM so it can reach the policy bridge.

The launcher prints the run directory on stderr. Read `report.json` for per-task scores, steps, failures and clamps, `source.json` for the source and staged revisions, and `journals/` for per-episode evidence. A seed-0 run exercises both tasks. Use the [evaluation bank](../evaluation/README.md#run-a-bank) for paired promotion decisions. Judging uses amd64 and an RTX PRO 6000.

Run `make local-engine-stop` when finished. To use another port, start the engine with `make local-engine LOCAL_ENGINE_PORT=18092` and pass the same port in `--engine`.
