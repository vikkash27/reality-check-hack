# Same-start action and camera check

This development pair presents a bolt and a washer on the same physical table. One repetition requests the bolt in the tray, and the other requests the washer in the tray. The runner requires identical initial simulator, proprioception and current-image hashes, a shared policy-facing task ID, different instructions and different goal images. The native 1,200-tick horizon, 60-second cumulative action budget and protective stops apply to both. The pair tests the joint effect of goal and text. It cannot distinguish their individual contributions.

| Participant | Requested | First gripper contact | Verified pickup | Settled in tray | Native outcome |
|---|---|---|---|---|---|
| Direct-action v1 | Bolt | Table, tick 91 | None | No | 0.00, force stop at 109 |
| Direct-action v1 | Washer | Table, tick 78 | None | No | 0.00, force stop at 91 |
| Learned endpoint v1 | Bolt | Fixture, tick 555 | None | No | 0.00, force stop at 560 |
| Learned endpoint v1 | Washer | Washer, tick 67 | Both jaws, 177.54 mm peak lift | No | 2.42, force stop at 180 |

On the washer request, both jaws held the lifted washer at tick 105. Contact ended at tick 148 with commanded aperture still zero. The native goal stayed unmet. The separate successful washer in the training chat was a different start. All groupings here refer to development evidence.

[Washer in transit at tick 144](http://127.0.0.1:8765/practice-replay.html?run=bespoke-endpoint-v1-pair&episode=episode-2&step=144) · [Bolt request](http://127.0.0.1:8765/practice-replay.html?run=bespoke-endpoint-v1-pair&episode=episode-1) · [Earlier direct-action bolt](http://127.0.0.1:8765/practice-replay.html?run=bespoke-direct-v1-pair&episode=episode-1) · [Earlier direct-action washer](http://127.0.0.1:8765/practice-replay.html?run=bespoke-direct-v1-pair&episode=episode-2)

## Reproduce on the evaluation Mac

From the root of this worktree with native desktop rendering available, run the following. Use a fresh output directory for each repeat.

```sh
pack="$PWD/.local/transfer-scorecard/newest-pack/reality-check-practice"
actor="$PWD/.local/bespoke-pairs/actor-only"
python=/Users/vikkash/Downloads/reality-check-practice/engine/.venv/bin/python
training=/Users/vikkash/.codex/worktrees/2f3b/reality-check-hack
export PYTHONPATH="/Users/vikkash/.t3/projects/reality-check-hack/.local/playground/cv413"
export VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1
"$python" -m evaluation.bespoke_pairs.run --actor endpoint --pack "$pack" \
  --source "$actor/source" --weights "$actor/weights" --out .local/bespoke-pairs/repeat-endpoint
"$python" -m evaluation.bespoke_pairs.run --actor direct --pack "$pack" \
  --source "$training/.local/release-2310/pure-source" --weights "$training/.local/release-2310/pure-v1" \
  --out .local/bespoke-pairs/repeat-direct
python3 -m evaluation.practice_artifacts journal .local/bespoke-pairs/repeat-endpoint/report.json \
  --journals .local/bespoke-pairs/repeat-endpoint/journals --id bespoke-endpoint-repeat \
  --title 'Learned endpoint repeat' --execution 'Mac native CPU, protective stops enabled'
```

The source and weight files are hash-checked before inference. The endpoint freeze identity is `692de02a936d66b5b6a1f00bee25c60c9b221ed87d97c9064df1e0440c0f96bb` and the checkpoint digest is `d430b8fa594170dfb19e4a18110bc684815f7a264d69ea84aaa4c1d1c0b1dfbb`. The direct model's source is `584f39fa0507e0676a8cf2ee47b66126cbf7304d` and its checkpoint digest is `1519d5a92b101a725117af68a741c61136ba52d6fbba5e2a56cf70740f204afb`. Both use pack `b19c5a62c68c830ffa174b880e1d592a42abd9bc`.

`case-bolt/requests.jsonl` and `case-washer/requests.jsonl` contain the raw seven outputs and the decoded SDK rows. The corresponding `ticks.jsonl` files record the executed prefix of each chunk, commanded target changes, measured aperture, geometry contacts and part poses. Native geometry and contacts are observable only by the evaluator. The direct network emits six arm logits and one gripper logit per row. The endpoint actor uses wrist landmarks at reset and a learned stage selector trained on labelled controller demonstrations. It predicts six joint endpoints and an aperture, then repeats a numerically bounded increment across six ticks. Later images do not update its visual estimate. Exact pin files and full camera journals are stored locally outside Git.
