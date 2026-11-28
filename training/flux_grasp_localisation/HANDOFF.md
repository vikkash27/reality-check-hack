# DEX-12 bolt grasp localisation

**Keep the geometric champion.** The native FLUX readout identified the specified point on the shank within 8 mm on 42 of 202 parent-held-out frames. Its median planar error was 16.6 mm and its 90th percentile was 62.8 mm. Early approach gave 17/101 within tolerance and late approach gave 25/101. The five calibrated 90% radii ranged from 58.9 to 138.5 mm. They covered both frames on 89/101 held-out parents. The preregistered gate required a radius of at most 8 mm and at least 90% parent coverage.

The separate four-parent validation set had one accurate FLUX estimate in eight frames, a median error of 17.4 mm and a calibrated radius of 144.1 mm. Three lying bolts and one leaning bolt make this a small check. The cross-validation population also included 17 standing bolts.

## Paired estimates

| Estimate | Frames with estimates | Median error | 90th percentile | Within 8 mm |
|---|---:|---:|---:|---:|
| Native FLUX, 12 × 20 | 202/202 | 16.6 mm | 62.8 mm | 42/202 |
| Shared FLUX cache, 5 × 6 | 202/202 | 27.5 mm | 62.1 mm | 13/202 |
| Matched RGB patches, 12 × 20 | 202/202 | 20.0 mm | 207.7 mm | 33/202 |
| Native head, zeroed features | 202/202 | 164.5 mm | 280.4 mm | 0/202 |
| Champion rigid pose registration at reset | 188/202 | 4.3 mm | 10.2 mm | 160/188 |

The 5 × 6 comparator reused the ACT hybrid cache after its 105 parent checksums and published completion marker were verified. It uses the same 210 decisions and readout. Its result was recorded after the stop decision.

The native encoder supplies useful image information. Median error in the selected single-view peak was 13.4 px in the wrist view, 95.2 px on the left and 25.7 px on the right. Each native grid cell spans 32 input pixels. There is a second source of error after image localisation. Feeding exact visible target pixels to a continuous least-squares triangulator with public nominal cameras still gave 9.8 mm median error and 16.6 mm at the 90th percentile. The conclusion applies to this readout, calibration and parent distribution.

## When a correction would be useful

Seven of the 101 parents lacked a champion rigid registration. On their 14 frames, FLUX reached tolerance three times and RGB twice. On the 188 matched frames, FLUX reached tolerance 39 times. Substituting every FLUX estimate on those frames would have turned 126 accurate rigid estimates into misses and five misses into accurate estimates. These are paired changes in estimated position. No action was taken. The champion's separate single-frame wrist refinement was unresolved on 67 frames, where FLUX reached tolerance 23 times. A missing component fit alone does not establish that the full controller would fail.

All 105 archived trajectories had already passed the collection team's placement and replay checks. Their match frequencies describe successful demonstrations. They cannot estimate the occurrence of unresolved states in fresh competition resets.

## Physical decision and latency

The uncertainty gate stopped the experiment before any joint or gripper intervention. The reserved 98177000–98177099 panel and the seal remain unopened by this lane. Lifts, placements, protective stops, false physical interventions and end-to-end request latency are unmeasured. There is no model export or submission candidate from this experiment.

Native extraction took 311 ms median and 321 ms p95 per three-current-view decision on an H100 80 GB. These timings include JPEG decode, encoding and transfer of the maps to CPU. Peak allocated GPU memory was 36.9 GiB. The native readout with cached maps on macOS took 9.8 ms median and 25.4 ms p95. The original RTX allocation was cancelled while queued. H100 timings apply only to the measured extractor. Modal metered 262.0 H100 seconds. Across this lane’s sandboxes, estimated compute was $0.365 before credits, storage and egress. [Metering details](evidence/compute.json) · [Modal rates](https://modal.com/pricing)

## Handoff record

DEX-12, core learning lane, Teammate 2 accountable. Input code was main `f9b931e`. The protocol was committed at `cfd7d3f` and the readout at `efde240`. The owned paths are this directory and the scoped unit test. The existing shipping geometry is `7dc723c`. The additional rigid comparator uses the public goal and retains its last registered object pose through the two observations.

The only prediction target was the XY displacement from the palm to a point 16 mm along the shank from the bearing face. Fitting used each parent's middle approach and last pre-close descent decisions. Across the five held-out folds, each parent served once for scoring. Calibration used separate parents and the worse of their two errors. The learned models saw current wrist, left and right images plus the public palm pose to project camera rays. The offline labeller alone used privileged object geometry, simulator camera perturbations and replay IDs.

The extraction used the 17e77e6 native adapter, pretrained FLUX.3 Action base `d540a6a8034004c43eb81758d2ca6ab645882126` and the original v13 image. The ACT release manifest starts `328b1e53`, and the frozen 300 index starts `71cd7d2e`. Two decisions per parent times three cameras gave 630 byte-matched JPEGs on 95 native Mac and 10 original Linux/Mesa replays. No independent layouts were added.

All four scoped tests passed. The scaffold suite passed with 287 tests run and 13 skipped. Its official self-test used the hold fixture. The actual encoder and the frozen-feature ablation were exercised in the offline localisation study. No dependencies were added.

[Protocol](PROTOCOL.md) · [Reproduction commands](REPRODUCE.md) · [Per-condition results](evidence/localisation.json) · [Private artifact index](evidence/artifacts.json)
