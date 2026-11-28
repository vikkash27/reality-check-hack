# Exact Run 88 kit replay review

The successful and failed ordered-kit replays were reproduced through SDK HTTP using submitted source `0e7093872f5d566e50d3d9917dfa797b77c45910`, the cached Run 88 calibration, and pack `60b22acaa2deda6b93b18d8af04e178f62a7c561`. Each replay matches its earlier paired experiment's outcome and step count.

`kit-review-with-offline-labels.rrd` contains three current-camera JPEG streams, three static goal JPEGs, commanded joint deltas, measured joint state, measured and commanded gripper opening, policy phases, local HTTP timing, and terminal outcomes. The images are logged at the actual decision cadence. Separate evaluator labels are explicitly stored under `offline_only`, including per-part goal predicates, distance to goal, part positions and safety peaks. These labels were never included in the policy request.

Rerun SDK 0.44.0 wrote the recording locally. Rerun's reader verified the saved file without error and decoded the failed arm-action and successful gripper entities into the adjacent inspection text files. The recording contains 204 chunks, 165 entity paths and 26,922 rows. The review used those decoded traces and direct inspection of the recorded JPEGs, with no viewer or GUI session opened.

## Failed seed 746700, office

The policy completed zero placements, scored zero and reached the 1,200-step horizon. Every arm command was zero. The commanded gripper stayed at the initial measured opening, 0.9967845. There was no protective stop and neither goal predicate was ever met.

The first failed phase is fixture registration at step zero. Diagnostics report `unobserved fixture` and an empty placement list. The HOME goal wrist image crops the fixture at its top border. Its largest fixture component has bounding box `[190, 0, 149, 132]` pixels. The two longest relevant edges, projected onto the tall fixture plane using the correct HOME wrist camera, measure 191.06 mm and 192.96 mm. The estimator requires a 215–245 mm edge, so every edge fails that geometric gate. Neither the legacy pose nor HOME produces a candidate, and the later silhouette overlap test receives no estimate. This explains the observed immediate hold.

The recorded goal right view shows the complete fixture and nut seat, with its largest fixture component at `[241, 125, 157, 130]` pixels. The left fixture component also fits within the image at `[211, 177, 234, 153]`. Those views contain information for a side-view recovery candidate. The current path derives fixture registration from the wrist goal first and returns early when it fails. A corrective side-view estimator still needs its own metric accuracy and physical paired evaluation.

The wrist view also shows a loose larger bolt and a nut near the fixture. Visual availability alone does not establish a reliable grasp, and the policy never attempted one in this replay. The observed failure precedes object selection and control.

## Successful seed 746701, real_cell

The policy completed both ordered placements at step 646 and scored 71.3867694. The HOME goal wrist contains a complete 228.23 mm edge, which passes the length and heading gates. The full fixture silhouette overlap is 0.9618269, above the 0.65 registration threshold. The legacy camera estimate fails, and the HOME estimate is selected.

The commanded gripper starts open at step zero, closes at 104, opens at 232, closes again at 398 and opens at 638. Offline goal labels first mark the nut placed at 235 and the small bolt placed at 641. The episode succeeds after the required hold. The commands include 582 arm-motion rows.

The wrist JPEG at step 128 shows the nut between the fingers. The side JPEG at step 614 shows the released nut already in its pocket while the gripper aligns the bolt above its hole. The phase trace transitions through nut approach, close, lift, transfer, release and retreat, then bolt approach, close, lift, orient, pivot, align, insert and open. These camera and action observations agree with the separately labelled ordered placement result. No protective stop occurred.

## Files and reproduction

Each seed directory holds the full policy JSONL, initial camera and goal JPEGs, registration audit, terminal summary and `offline-ground-truth.json`. Selected successful contact-stage JPEGs are also extracted for review. `pixel-crop-audit.json` records image bounds. `rerun-stats.txt`, `rerun-failed-action-inspection.txt` and `rerun-success-gripper-inspection.txt` contain actual saved-recording inspection output.

`record_replays.py` records the exact source over fresh local resets. `build_review.py` converts the resulting public observation/action journals and evaluator-only labels to the Rerun artifact. Both scripts are in the parent `.local/flux-lead-eval` folder. They use local-only development dependencies installed in `rerun-deps`. Source code, judging dependencies and the policy export were untouched.

The two cases are authored diagnostics. They establish the specific registration failure and a successful ordered execution on these starts. Official hidden-task performance and AMD64 runtime behavior require their own results. Modal spend was zero.
