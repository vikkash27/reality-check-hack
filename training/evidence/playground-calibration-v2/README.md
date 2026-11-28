# Result of the native FLUX calibration

The calibration reduced joint and gripper error relative to V1 on all three evaluation panels. The stationary control achieved the lowest error for both channels on every panel, including when the comparison considered only dynamic action rows. The candidate failed the prespecified gate and no alternative overlay was published.

Each table entry gives joint MAE (radians) followed by absolute gripper MAE. The balanced metric averages the dynamic and stationary parent means equally. The underlying report contains every phase and task.

| Panel | Subset | Hold | V1 | Calibrated FLUX |
|---|---|---:|---:|---:|
| legacy | balanced | 0.00234 / 0.095 | 0.00978 / 0.339 | 0.00416 / 0.216 |
| legacy | dynamic | 0.00449 / 0.177 | 0.01092 / 0.379 | 0.00530 / 0.263 |
| legacy | all_steps | 0.00364 / 0.166 | 0.01039 / 0.367 | 0.00487 / 0.244 |
| fresh_real | balanced | 0.00213 / 0.085 | 0.00963 / 0.313 | 0.00367 / 0.192 |
| fresh_real | dynamic | 0.00413 / 0.146 | 0.01087 / 0.356 | 0.00475 / 0.191 |
| fresh_real | all_steps | 0.00347 / 0.129 | 0.01044 / 0.345 | 0.00439 / 0.194 |
| prospective_nut | balanced | 0.00141 / 0.153 | 0.00870 / 0.500 | 0.00339 / 0.278 |
| prospective_nut | dynamic | 0.00249 / 0.302 | 0.00946 / 0.503 | 0.00324 / 0.304 |
| prospective_nut | all_steps | 0.00237 / 0.286 | 0.00938 / 0.503 | 0.00326 / 0.301 |

On fresh real human episodes, swapping only the three RGB views between different parents of the same task changed calibrated joint outputs by 0.00213–0.00474 rad MAE across nine swaps. The corresponding V1 changes were 0.000061–0.000551 rad. On three prospective nut swaps the ranges were 0.00267–0.00283 and 0.000063–0.000339 rad respectively. These checks measure camera sensitivity while instruction, measured state, and sampling noise stay fixed. The output errors above determine whether that sensitivity helped.

Native reconstruction of the transient calibrated head reproduced its probe prediction exactly. The 203.14-second RTX PRO 6000 sandbox cost an estimated $0.29 at the requested CPU and memory allocation. Training-only three-fold selection chose penalty 0.0001 from the five specified values. The six unaffected real parent IDs and all four attempted prospective seeds are recorded in [the frozen design](design.md).

The exact 510-window source index is persisted in Modal volume `reality-check-flux3-pilot` at `runs/calibration-20261128T135708Z-e09baf2a/sources.json`; its hash is recorded in [the report](report.json). [Launch and source digests](launch.json) · [Modal compute rates](https://modal.com/pricing).

## Next fine-tune to test

Start the next FLUX challenger from a hold-residual action head. At each observation its initial mean should emit six zero target increments and repeat the measured gripper opening. Fit a correction in these output units through the seven-dimensional UR12e action and state input projections, the UR12e output projection and low-rank adapters in the last two shared transformer blocks. Use an explicit supervised loss on the fixed serving sampler's joint increments and absolute gripper targets alongside the native flow objective. Zero-initialize the added residual, and verify that initialization actually matches the hold action in the served 16-slot chunk. A zero flow projection by itself leaves the sampler noise in the returned actions.

Keep the real and simulator gripper scales explicit. In the selected real training windows, 1,712 of 3,456 gripper commands were 0.8 and 994 were 0.0. In the simulator training windows, all 2,304 were either 0.0 or 1.0. The command differed from the initial measured opening by more than 0.10 on 49% of real rows and 78% of simulated rows. Sample grasp, lift and release transitions across multiple parents and object orientations. Supervise successful applied simulator actions and audited real proxies with separate source weights. These counts do not establish a physical conversion between 0.8 and 1.0.

Compare the new head against hold on an additional frozen parent panel, with separate dynamic joint and gripper results. Include an identical model trained with proprioception and text only. The RGB swap test already shows that V2 responds to pictures. The paired image ablation would test whether the pictures improve action selection. Before promotion, run matched public closed-loop seeds and require improvement in grasp, lift and placement progress, then completion. Prioritize collecting successful demonstrations on tilted parts and under occlusion for these tests. Current nut demonstrations all come from flat starts.
