# Parallel public MuJoCo capture on an M4 Pro

Four independently spawned competition environments sustained **97.6 steps and three-camera captures per second** once reset, compared with 39.1 from one environment. For this short four-seed batch, two and four processes both delivered about 32 steps/s after including process creation, full resets and shutdown.

| Processes | Steady steps/s | Steady camera triplets/s | Whole-run steps/s | Startup s | Reset waves + initial capture s | Total wall s |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 39.08 | 39.08 | 25.55 | 0.51 | 0.65 | 3.76 |
| 2 | 63.40 | 63.40 | 32.01 | 0.57 | 0.74 | 3.05 |
| 4 | 97.58 | 97.58 | 31.98 | 0.72 | 1.19 | 3.10 |

Each cell is the median of two trials. Worker counts ran in the order 1, 2, 4, 4, 2, 1. Each trial used public bolt-to-tray seeds 20040–20043, with the standard 1,200-step episode limit. After a full reset, the worker applied 24 small deterministic moves that alternated direction and changed gripper opening. Each applied step produced wrist, left and right current JPEGs at 640 × 360 and quality 90. We decoded, checked and hashed all three RGB images. All six trials returned exactly 96 steps, 96 post-action triplets and 17,606,931 post-action JPEG bytes. For every seed, the ordered image and physics-state hashes matched across all trials. [Raw timings, engine revision and checksums](mac_m4_pro.json)

Startup includes spawning, loading the engine and constructing an environment per process. Reset and steady timings sum the critical-path wall times of synchronized seed waves. Initial camera triplets count toward reset time, while per-step triplets count toward steady throughput. Whole-run time also includes synchronization, teardown and process exit. Disk writes of the images, HTTP transport, policy inference and learning are outside these measurements.

The host had 24 GiB of unified memory, eight performance cores and four efficiency cores. BLAS and OpenMP thread limits were one per process; macOS scheduled the processes without explicit core pinning. Physics ran in native MuJoCo 4.0.1 with local CGL rendering. Aggregate child CPU usage peaked at 10.86 seconds per trial, with individual process peak RSS between 1.21 and 2.08 GiB across trials. The one-minute system load average ranged from 3.66 at the start to 3.73 at the end. These short measurements support Mac-based data capture feasibility; Isaac Lab GPU-vectorized environments require a separate measurement.

## Reproduce

Use the organiser's engine Python environment with MuJoCo and Pillow installed. Run from the repository root with a fresh output filename.

```sh
"$ENGINE_DIR/.venv/bin/python" evaluation/evidence/sim_throughput/benchmark.py \
  --engine-dir "$ENGINE_DIR" --out /tmp/mac-mujoco-throughput.json
```
