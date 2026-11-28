# M30 bolt transport to the tray

On 16 fresh matched layouts, the camera-guided transport placed the M30 bolt **14/16** times. The frozen tray controller placed it **8/16** times. The new controller recovered six episodes and preserved every baseline success. Mean native score rose from **49.74 to 86.76**. The panel used even seeds 216–246 in four public rooms. The promotion panel and final banks were excluded from development and evaluation. [Control](evidence/fresh-baseline.json) · [Challenger](evidence/fresh-challenger.json)

| Fresh starting pose | Frozen placements | New placements |
| --- | ---: | ---: |
| Lying | 6/7 | 7/7 |
| Standing on head | 0/5 | 4/5 |
| Leaning against fixture | 2/4 | 3/4 |

| Fresh room | Frozen placements | New placements |
| --- | ---: | ---: |
| Industrial bay | 1/5 | 4/5 |
| Workshop | 2/5 | 5/5 |
| Real cell | 3/4 | 3/4 |
| Office | 2/2 | 2/2 |

## Pickup and release

On eight independent development layouts (even seeds 200–214), the baseline raised the correct bolt by at least 55 mm on seven runs but finished only three. In several failures, the controller entered the tray-lowering stage with a held bolt, waited for an unreachable waypoint, then returned to the pickup site. Opening at a 190 mm palm height above the tabletop, before the fingers reached the 22 mm lip, gave seven placements on the same layouts. The one remaining failure was a bolt leaning against the tall fixture face. [Development control](evidence/development-control.json) · [Release-height ablation](evidence/development-release-only.json)

For that pose, the new route compares the visible silhouette in the current and goal side images with the published M30 head and shank dimensions. It evaluates lying, head-down standing and wall-supported poses in the calibrated camera frame. The leaning grasp centres the jaws on the shank toward its head, then pulls outward and upward before carrying the bolt over the fixture. Measured palm position closes the waypoint loop, and measured jaw opening checks occupancy after extraction. Other poses use the existing wrist-refined grasp with the earlier release. The complete staged policy placed all **8/8** development bolts. [Development challenger](evidence/development-v1.json) · [Pose model](pose.py) · [Control law](controller.py)

On the fresh panel, evaluators confirmed target contact during a lift of at least 55 mm in **13/16** baseline and **14/16** challenger trials. The terminal scorer confirmed a released, resting bolt in the tray in **8/16** and **14/16** respectively. All 32 deterministic diagnostic replays reproduced the original initial-state and action hashes. Post-opening drift measures the largest planar bolt-centre displacement after opening relative to its location when opening began. Among completed episodes, median and maximum were **3.6 / 39.6 mm** for the baseline and **4.2 / 29.8 mm** for the challenger. The two distributions cover different sets of successes. These measurements run until the scorer ends each episode and include motion as the bolt settles.

The remaining misses were a standing bolt (230) and a leaning bolt (242). Neither reached the 55 mm lift threshold. The standing episode issued a release after an empty or incorrect pickup. The leaning episode stayed in the ordinary approach/retry path and finished without a release. The fresh panel was inspected after freezing the candidate. The study measures native public simulation with a known part and tray. It has no hardware or official portal score.

## Reproduce or integrate

The experiment used the existing guarded public instruction router. It dispatches the new executor only for the canonical bolt-to-tray skill, with no simulator task ID, seed or room in the decision. The exported participant entry point is `bolt_transport.entrypoint:TransportPolicy`. The official offline self-test on the pinned local v13 ARM64 image passed **10/10**, including valid actions, readiness and HTTP contract. The judged AMD64 runtime was not exercised. [Entrypoint](entrypoint.py) · [Export](export.py) · [Self-test](evidence/arm64-selftest.txt)

```sh
export PYTHONPATH=.:rc_sdk:.local/playground/cv413
engine_python="$HOME/Downloads/reality-check-practice/engine/.venv/bin/python"
"$engine_python" -m unittest discover -s tests -p test_bolt_transport.py -v
"$engine_python" -m evaluation.challengers.bolt_transport.export /tmp/m30-transport-export
"$engine_python" -m evaluation.challengers.bolt_transport.benchmark --fresh --baseline --out /tmp/m30-control.json
"$engine_python" -m evaluation.challengers.bolt_transport.benchmark --fresh --out /tmp/m30-challenger.json
```

The control uses the cached Kazy code and calibration through the existing hybrid router. The challenger reuses those weights. The staged source SHA-256 values, engine provenance, numbered stages, action hashes and evaluator measurements are in each JSON. Frozen controller SHA-256 is `10d6bd43f6a73672f7d21746fba4a6f2596b07fd0f5e1bc2bbb95154b749d248`. The next integration comparison can pair this bolt route with the independently developed washer route on new layouts.
