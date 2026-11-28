# ML-03 standalone learned motor handoff

Retain the adaptive release. This standalone fitted model produces its own actions and completed two new final nut-to-tray placements, but it lost eight canonical comparison wins and triggered eight simulated force stops on sixteen final layouts. It is an experimental no-go checkpoint for the user-authorized model publication.

The branch is `learning/action-corrections`, starting at main `f9b931eecc4407231d894b8780c8025e2bca1522`. Owned code is `training/action_corrections/`. The teacher and comparison are frozen at `c11228afb56e525935cc41873a57bb8172a947c1`, with calibration `3aa6a607cc642162ffb4c6c0946070bb4abf1fed` and organiser pack `60b22acaa2deda6b93b18d8af04e178f62a7c561`. The core learning lane has Vikkash as sponsor.

The actual fitted checkpoint is `.local/action-corrections/weights-v1/`. Four ridge trajectory heads predict 64 six-joint targets plus a gripper schedule from task context, initial current/goal RGB geometry, coarse RGB summaries and measured state. A generic tracker emits four-step prefixes, capped at 0.018 rad per step, without any call to the adaptive action generator. Motor actions differ from the comparison on every final pair. The matrices have 104,832 stored coefficients each and rank at most the number of successful parent examples minus one, from three to six per context.

Only twenty successful parent layouts trained the motion arrays, comprising seven bolt tray, four washer tray, four nut tray and five nut pocket episodes. Their 5,294 exact applied commands include successful retries and nut push/reacquisition phases. Failed teacher episodes contributed no labels. There were 32 distinct training parent layouts, with eight pocket instruction corrections recollected and the invalid earlier pocket attempts excluded. Four pilot reruns were diagnostic only. Each admitted trace independently reproduced all command targets, measured joints, applied actions, phases, features and physics hashes. The feature-only inference export reproduced all forty captured training-start feature arrays exactly.

The final panel freezes sixteen independent layouts and two held-out rooms. It changes source yaw and the nut-pocket geometry from M30 to M24. The learner initiated 16/16, picked up 3/16 and correctly released and settled 2/16. The adaptive canonical comparison initiated 15/16, picked up 10/16 and placed 8/16. Learned successes 7793102 and 7793106 are paired gains. All eight adaptive completions are lost by the learner. Eight learned episodes hit the enabled force stop, with zero adaptive stops. On unfamiliar paraphrases, adaptive initiation was 0/16, learned initiation was 16/16 and learned placements stayed 2/16. Canonical and paraphrased learned applied-action hashes match on each layout.

The separate ordered M16 insertion plus washer tray block, seeds 7794100–7794103, produced abstentions and zero assemblies. The learned policy has no trained composition controller. The four public controls finished 0/4 learned versus 3/4 adaptive, with two learned force stops. The primitive safety failures reject a further zero-shot chaining experiment for this checkpoint. The full metrics and pair-level receipts are in [result.json](evidence/result.json).

The actual export passed `ALL PASS`, 10/10, locally and in network-blocked v13 image `sha256:35798e9e7beb1bad67e375b3b8b6ad4173672dd4bd72c33e182bfba9ea3850f4`. That CPU sandbox ran for 6.23 seconds, an estimated $0.001 in compute excluding build/storage. No GPU was allocated by this lane. The local full successful HTTP episode consumed 0.171 seconds for 82 calls, startup 0.015 seconds, and matched its native applied actions and score. The live act ceiling is 60 seconds. Full judged-runtime physical evaluation and hardware deployment remain unverified.

The public snapshot includes only newly fitted tensors, inference code, factual geometric constants, licence, attribution, training provenance and model card. Organiser JPEGs, geometry assets, rooms and SDK are excluded. The original rendered dataset remains private in this worktree. The parent owns the one authorized Hugging Face upload. No official submission was made.

A compact decision log is retained below.

```mermaid
flowchart TD
    A[Successful multi-task teacher traces] --> B[Verify commanded increments and replay]
    B --> C[Fit standalone conditional joint trajectories]
    C --> D[Independent final and unfamiliar instructions]
    D --> E[2 of 16 placements and 8 force stops]
    E --> F[Keep adaptive release]
    C --> G[Offline self-test and experimental publication]
```

Reproduction uses the pinned engine on `PYTHONPATH`, the compatible Python 3.12 environment and `RC_SAFETY_STOP=enforce`. Run `training.action_corrections.collect` for the training/dev banks, `fit` on the accepted data, `evaluate` separately for dev/final/novel/public, `verify` for all successful teacher traces, `report` for the handoff, `export` for the offline bundle and `verify_runtime` for exact-image checks. The executable command arguments are captured in the experiment code and private logs. A fresh model development effort should address temporal alignment and closed-loop re-observation before expanding the task vocabulary.
