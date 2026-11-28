# Mac practice and replay

- [Live playground](http://127.0.0.1:8771/) runs the supplied public simulator on the Mac. Select either public task, set the seed and reset. Choose Wrist, Left or Right to inspect the current and goal views. **Step one chunk** calls the cached Kazy VisionIK release. [Recovery recordings](http://127.0.0.1:8771/recordings) show saved local fault and retry runs.
- [Mac public comparison](http://127.0.0.1:8765/?run=mac-grey-kit-872410&compare=mac-run88-872410) compares the grey-kit challenger with frozen Run 88. Each row's **Replay** link opens six JPEG streams and the outcome. Expand **Runtime provenance** for the engine, pack, policy, seed and timing settings.
- [Archived Modal policy comparison](http://127.0.0.1:8765/?run=modal-eight-flux-v1&compare=modal-eight-hybrid) shows the downloaded eight-case public practice bank. The frozen geometric hybrid completed 4/8 with a mean of 48.54. Fitted FLUX V1 completed 0/8 with a mean of 0.00. These historical reports measure direct policy calls on RTX PRO 6000. They do not contain the policy runs' image bodies.
- [Frozen demonstration catalog](http://127.0.0.1:8796/) shows 312 recorded rollouts. [Modal seed 23691000 in Rerun](http://127.0.0.1:8796/open/23691000) is a separate teacher demonstration recorded on Modal Linux/Mesa. The verified private shard supplied the original camera and trajectory data. It scored 90.46 in 411 steps. Rerun has Current and Goal tabs, a step timeline and measured and commanded gripper plots.

All services bind to loopback. The console and playground use separate simulator processes, with one active episode per process.

## Measured Mac comparison

The two participants ran on the same public reset seeds and settings with participant pack `60b22acaa2deda6b93b18d8af04e178f62a7c561`, MuJoCo 4.0.1, Mac arm64 CGL, three cameras and a 1,200-step horizon. The two participants used the same five verified files from `Kazybek/dexterous-visionik-v1@ab823f483316f619f091c7a2201249b8ef1f5127`. The six reset camera hashes matched for each pair. Both controllers completed 2/2 cases with mean 87.98.

| Public task, seed 872410 | Frozen Run 88 | Grey-kit | Steps | HTTP /act time, Run 88 / grey-kit |
|---|---:|---:|---:|---:|
| Bolt to tray | 95.14 | 95.14 | 297 | 0.101 s / 0.097 s |
| Bolt and nut to fixture | 80.82 | 80.82 | 641 | 0.366 s / 0.352 s |

The scored runner used a **60-second cumulative HTTP `/act` budget per repetition**. The EngineExchange **New Policy Run → Run rules · v8** panel supplied by Vikkash on 28 November at about 21:50 London confirms 60 seconds and 60 simulated seconds. The older runner writes a published 90-second constant in some raw reports. For the saved Mac runs, `protocol.act_budget_s` records the actual 60-second setting used by the runner. The historical Modal paired bank used direct policy calls without a cumulative cutoff.

The official scores of 6.40 for Run 33 and 14.52 for Run 88 include hidden tasks. The Mac engine exposes two public tasks and cannot reproduce the official leaderboard aggregate, Linux image isolation or RTX PRO 6000 inference. Use the pinned rc-policy-v13 image for release verification. The dashboard also specifies a 60-minute submission cooldown, a 107.4 GB model limit and the 29 November 12:30 London deadline. This workflow uses no submission slot. [Archived Run 88 evidence](evidence/run88-handoff/README.md)

## Restart from a team checkout

Import the current participant ZIP, then prepare a native Python with the engine and runner dependencies. On this Mac the services already use the verified engine and runner libraries from the saved environments. The commands below show a clean setup.

```sh
make pack PACK_ZIP=/absolute/path/to/the-current-participant-pack.zip
pack="$PWD/.local/contestant-pack"
uv venv --python 3.12 .local/mac-practice-venv
macpy="$PWD/.local/mac-practice-venv/bin/python"
uv pip install --python "$macpy" -r "$pack/engine/pyproject.toml" \
  'httpx==0.28.1' 'huggingface_hub==1.33.0' opencv-python-headless
```

In one terminal, start the benchmark engine.

```sh
PYTHONPATH="$pack/engine" MUJOCO_GL=cgl "$macpy" -m rc_engine --port 18091
```

In another, start the console. Set the candidate checkout, committed revision and matching weights directory. Fresh clones can omit the four candidate flags to start in report and hold-smoke mode.

```sh
"$macpy" -m evaluation.bench_server --native-pack "$pack" \
  --candidate-repo /absolute/path/to/checkout --candidate-revision FULL_GIT_SHA \
  --candidate-weights /absolute/path/to/snapshot --candidate-weights-revision MODEL_SHA
```

Open [the console](http://127.0.0.1:8765/) and choose **Frozen Run 88 comparison** to rerun both public tasks at seed 872410. Review **Environment smoke** first for a new checkpoint. Add `--candidate-subdir` if the committed manifest is below the repository root. Native runs copy exact committed source and use the supplied SDK on loopback. They write reports and sampled JPEG journals under `.local/bench`. For Docker image practice, the original [benchmark console guide](../docs/BENCHMARK_CONSOLE.md) still applies. A full Mac episode can take tens of seconds or longer depending on camera and controller cost. Journals that keep images can run to tens of MB per episode.

To run the frozen incumbent on the same engine, use an idle console and run this from the team checkout. Use fresh output directories for each run. To capture the challenger from the terminal, substitute its commit and weights and choose a new output directory and label.

```sh
"$macpy" -m evaluation.native_practice --pack "$pack" \
  --repo /absolute/path/to/checkout --revision 0e7093872f5d566e50d3d9917dfa797b77c45910 \
  --weights /absolute/path/to/the-pinned-calibration \
  --weights-revision ab823f483316f619f091c7a2201249b8ef1f5127 \
  --seeds 872410 --label 'Frozen Run 88' --output .local/runs/practice-run88-872410
"$macpy" -m evaluation.practice_artifacts journal .local/runs/practice-run88-872410/report.json \
  --journals .local/runs/practice-run88-872410/journals --id run88-practice-872410 \
  --title 'Frozen Run 88 · Mac public' --execution 'Mac native · public engine'
```

For the interactive playground, start a second engine with the same command on port 18094. Run the following in separate terminals. An explicit `--recordings` path can point at the saved recovery directory.

```sh
"$macpy" -m evaluation.playground_policy --native-pack "$pack"
"$macpy" -m evaluation.playground
```

This Mac's current console and support services were started through its user session. The worktree's `.local/mac-viewer/start-console.sh` and `.local/mac-viewer/start-services.sh` contain the exact cached paths used here. The latter takes one of `practice-engine`, `playground-engine`, `playground-policy`, `playground`, `catalog` or `rerun`. The existing data catalog and Rerun use the separately preserved collection worktree and Rerun SDK 0.26.2. Its 500 MiB cache lives in this worktree. The downloaded seed 23691000 is available there and in `.local/mac-viewer/23691000-modal.rrd`.

## Capture and bring back a Modal run

Use the same capture command in a future **public practice** sandbox with the pinned engine and policy already started on its loopback ports. Include this checkout in the sandbox image, install the supplied runner dependencies there, and point the command at the imported pack. Save the result to a unique subdirectory on your private writable Modal Volume. The runner records the camera bodies that were actually observed, plus the final observation, outcomes, commands and action timings. Its two endpoints require no forwarded ports.

```sh
python -m evaluation.native_practice --pack /pack \
  --engine http://127.0.0.1:8090 --policy http://127.0.0.1:8080 \
  --execution 'Modal AMD64 public practice' --label 'Modal candidate public capture' \
  --revision "$POLICY_GIT_SHA" --weights-revision "$MODEL_SHA" --runtime-image "$RUNTIME_DIGEST" \
  --seeds 872410 --images-every 16 --output "/capture/replays/$RUN_ID"
```

Once Modal has committed the volume changes, download the directory to the Mac and import its report and journals. If only the report was retained, omit `--journals` to show its outcomes and timing.

```sh
mkdir -p .local/downloads
modal volume get "$REPLAY_VOLUME" "replays/$RUN_ID" ".local/downloads/$RUN_ID"
python3 -m evaluation.practice_artifacts journal ".local/downloads/$RUN_ID/report.json" \
  --journals ".local/downloads/$RUN_ID/journals" --id "$RUN_ID" \
  --title 'Modal candidate public capture' --execution 'Modal AMD64 public practice'
```

For runs with the historical paired-bank format, import the folder containing `launch.json`, `environment.json` and `episodes.json` using `python3 -m evaluation.practice_artifacts modal-bank PATH --id modal-eight`. This verifies the recorded observation and physics identities for both arms before displaying the comparison. The importer accepts optional image journals in `journals/flux_v1` and `journals/hybrid`. Label Mac-simulated episodes with remote inference as such when importing their reports.
