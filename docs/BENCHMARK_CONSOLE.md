# Run and review local benchmarks

The Mac hosts MuJoCo, the pinned policy runtime and the benchmark queue. The hosted viewer opens saved results and local JSON files. Only the Mac launches jobs. One simulation engine runs one episode at a time. [Hosted results viewer](https://reality-check-benchmark-lab.vikkash27.chatgpt.site)

## Start the Mac console

Start Docker Desktop, then run these commands from the team checkout:

```sh
make pack PACK_ZIP="$HOME/Downloads/reality-check-contestant-pack.zip"
make local-engine
make bench
```

Open [the local console](http://127.0.0.1:8765). Choose a candidate and a suite. The hold controller tests plumbing. VisionIK is the camera/IK prototype whose bolt behaviour currently ends after lifting. Use the candidate actually selected by Kazy when testing a release. The engine setup and direct launcher are also available in the [local practice guide](PRACTICE_LOCAL.md#docker-desktop-on-apple-silicon).

### Test Kazy's candidate before pushing

Kazy's published bolt-placement policy is available at code `4437ceb9` and calibration `ab823f48`. Run `python3 -m evaluation.kazy_release` from the team checkout and open [Kazy's local console](http://127.0.0.1:8767/). The first launch stages the public code and calibration and checks each file. Subsequent starts reuse the pinned local copy. Select **Team release · 4437ceb9**. The other camera/IK option is the earlier grasp-only reference.

A local Git commit is enough. Start a console with the release checkout and its snapshot. Use a second port if the default console is already open:

```sh
python3 -m evaluation.bench_server --port 8767 \
  --candidate-repo /path/to/kazys-checkout \
  --candidate-revision FULL_GIT_COMMIT \
  --candidate-weights /path/to/the-candidate-snapshot
```

If the candidate's manifest lives below the Git root, append `--candidate-subdir path/to/policy`. A scripted candidate with no learned parameters can use a snapshot containing a README describing that controller. Open [the candidate console](http://127.0.0.1:8767), select the configured release, and run the environment smoke before full public episodes. A candidate change needs a new local commit. Restart the console with that commit and its matching snapshot. EngineExchange is involved only when Kazy chooses to submit.

## Choose a run between official submissions

| Question | Local run |
|---|---|
| Does this checkout start and return valid actions? | Environment smoke, 16 steps per public task |
| Can it finish a known case? | Two full public episodes at seed 0 |
| Does it recover under harder poses and instructions? | Four-case pressure screen; rerun the same cases on both policy revisions |
| Did it improve across the public distribution? | Eight-case quick bank and the paired [evaluation tools](../evaluation/README.md) |
| Does the improvement hold across rooms and difficult part placements? | Full 64-case pressure suite; budget this separately on CPU |

On this Mac the two full seed-0 episodes took 396 and 383 seconds. At that rate four full cases take about 26 minutes plus startup and 64 take about seven hours. Completion, policy latency, scene and machine load change those times. Smoke runs and file review can be much quicker. Keep the champion's reports so each comparison only needs a new candidate run.

The published final benchmark uses four repetitions per task. Its two public tasks contribute 25% of the contest total and its four anonymous tasks contribute 75%. The local pressure suite targets public failure modes and keeps the official scorer's episode scores alongside stricter diagnostic gates. Freeze the suite before comparing candidates, retain exact code and weights revisions, and compare on identical seeds. Once real accepted submissions accumulate, check whether local candidate rankings agree with observed leaderboard improvements. Predictive accuracy is unmeasured until those pairs exist. [Competition rules](competition/contestants/RULES.md#scoring) · [Pressure suite](../evaluation/STRESS_SUITE.md)

## Review and host results

Open a saved official practice `report.json` in the viewer to inspect per-task results on your own device. To share selected reports with everyone who can access a hosted copy, build a static directory:

```sh
python3 tools/export_bench_site.py --output .local/bench-publish-01 \
  --report .local/runs/PRACTICE_RUN/report.json
```

Replace `PRACTICE_RUN` with the directory printed by the launcher. Repeat `--report` to include more runs. The output contains the viewer, camera images, an index, the measured baseline and shareable report copies. The exporter removes local weights paths from the provenance block. Original reports and journals stay with the runner. Serve the output with a static web host, or preview it with `python3 -m http.server 8766 --bind 127.0.0.1 --directory .local/bench-publish-01`.

## Compare planners and direct-action models

Open **Model comparison** from the practice console. Download the blind case packet for a planner, then select one or more saved responses with **Score model responses** on the Mac. **Save comparison** exports a portable result that the hosted viewer can open. The saved Astra, Neon and Qwen comparison is included in both views. Under **Robot trials**, choose a saved planner and seed to execute its plan on the Mac. Inspect the paired washer camera frames or download the Rerun recording when generated locally. The eight-case classical versus FLUX comparison is available in both views. To run just this console without starting Docker, run the following from the repo and open [Model comparison on the Mac](http://127.0.0.1:8772/planners.html).

```sh
python3 -m evaluation.bench_server --port 8772
```

The instruction test measures whether the model picked the requested skills. The robot trials measure execution in MuJoCo. FLUX predicts joint actions directly, so its outcome belongs in the robot trials. Compare alternate controllers on identical scenes. Give Rerun the episode journal and record the first failed step, selected part, grasp outcome, final placement and cumulative action time. [Planner protocol](../evaluation/PLANNER_BENCH.md) · [Rerun journal review](../evaluation/README.md)
