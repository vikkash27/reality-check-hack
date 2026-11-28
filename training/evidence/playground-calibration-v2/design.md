# ML-02 native FLUX one-step calibration

V1 reduced held-out joint MAE by 8.1% while gripper MAE increased slightly. In a full public episode both the starting and fitted models scored zero. V1's frozen six-joint and gripper readout was trained against randomized flow timesteps and noise. The serving configuration always uses the same seeded noise at timestep one. This experiment fits the readout at that exact inference timestep.

For one Euler step, a change to the native projection subtracts the change in predicted flow from the returned normalized action. We capture the native projection's input tokens on each training observation, scale the difference between V1's predicted and labelled commands using V1's stored normalization, and solve a weighted ridge regression for the weight change. The immutable base model, camera pipeline, sampler, seed, action horizon and V1 normalization remain configured identically. There is one forward pass per request. The only changed model parameter is the UR12e projection matrix.

## Fixed comparison

The 360 fitting windows contain 16 labels each. Each parent receives equal weight. Within a parent, weight is divided equally between its available dynamic and stationary rows. A dynamic row has a joint increment larger than 0.002 rad in absolute value, or a gripper target farther than 0.10 from the opening measured at the window's start. Three folds split fitting parents within task and source. Five predetermined penalties span 0.0001 to 10, scaled by the mean diagonal of the weighted normal matrix. The selection score adds cross-validated joint and gripper MAE, each divided by its same-panel hold reference.

| Evaluation panel | Parents | Windows | Use |
|---|---:|---:|---|
| Legacy | 8 | 42 | Reuse every V1 validation window |
| Fresh real | 6 | 72 | Hold out entire human episodes 2 and 23 (tray), 34 and 42 (nut fixture), 47 and 57 (bolt fixture) |
| Prospective simulated nut | 3 eligible from 4 attempted | 36 | Reserve 12050–12053 in advance. The teacher declined the on-edge part at 12050. Retain all three successful episodes. |

The fresh real episodes were absent from the earlier experiment. To reconstruct their selection, take the first two eligible unused human parents per task sorted by SHA-256 of the literal prefix `playground-v2-new-parent-v1:` followed by the original source hash. No test panel participates in fitting or selection. Seeds 30000–39999 are reserved separately.

Each panel reports joint MAE (rad) and gripper MAE for dynamic, stationary, and all rows, first averaging within each parent. The acceptance score averages the dynamic and stationary parent means equally. Both errors must be lower than those of both V1 and the stationary comparator on every panel before publishing an overlay for closed-loop evaluation. The stationary comparator emits six zero increments and the initial observed gripper opening. The diagnostic also reports same-slot spread and changes under swaps of the complete RGB triplet between different parents of the same task, source and panel. The state, instruction and sampler seed stay fixed during a swap.

## Reproduce

Use the V1 input directories, real dataset and audit from the earlier fit. Set the prospective nut path to the capture-schema directory containing the admitted episodes. Run the following from the checkout holding the calibration modules.

```sh
python -m training.playground_fit_calibration_data --real-root "$REAL" --audit "$AUDIT" \
  --legacy "$WORK/real" --legacy "$WORK/tray" --legacy "$WORK/nut" \
  --sim-root "$TRAY" --sim-root "$NUT" --prospective-root "$PROSPECTIVE" --out "$WORK/calibration"
python -m infra.modal.playground_fit --upstream "$BFL_GIT" --input "$WORK/calibration" \
  --calibrate-from playground-20261128T134511Z-3485b12f --timeout 550 --output-root "$WORK/runs"
```
