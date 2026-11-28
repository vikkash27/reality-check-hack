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

If the policy container logs `[rc_runtime] ready` while the macOS launcher times out waiting for readiness, the launcher may be unable to reach Docker's internal policy bridge. Run the official launcher inside Docker's Linux VM. The policy keeps the image, isolated network and read-only mounts selected by the participant pack. Only the launcher container receives the Docker socket.

After importing the pack, starting the engine on port 8090 and committing the intended policy, run a short functional check:

```sh
make smoke-weights
tools/practice_desktop.sh .local/weights/contract-smoke --seeds 0 --max-steps 16
```

The script prints its run directory on stderr. It saves the official stdout JSON to `report.json`, stderr to `practice.log`, and per-episode journals under `journals/`. Pass `--engine http://127.0.0.1:PORT` for a different published engine port. Omit `--max-steps` to run full-length episodes. This uses the arm64 release on CPU. Judging uses the amd64 release on the RTX PRO 6000.
