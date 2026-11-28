# Blind transfer check of the combined export

The exported `combined.policy:CombinedPolicy` completed **0/2** non-final transfer tasks. It issued zero arm increments across all 2,400 applied steps. Its router recorded an empty plan and `unrecognised_instruction` for each request. The task-space constraint controller had completed both from identical initial six-view observations. [Results and source hashes](result.json) · [Constraint comparator](../constraints/evidence/native-pairs.json)

| Public instruction | Combined at step 360 | Combined at step 1,200 | Constraint controller |
| --- | --- | --- | --- |
| Put the yellow block into the teal bin. | 0/1 predicates | 0/1 | Completed at 233 |
| Stack the violet block on the green block. | 1/2 predicates | 1/2 | Completed at 235 |

The green support block starts on its platform, satisfying one stacking predicate before any action. The combined policy held the initial gripper opening on all 75 calls per scene and left the integrated arm targets exactly unchanged. Measured joint drift while settling was below 0.000001 rad on both runs.

The evaluator supplied a fixed opaque episode identifier, control step, schema version, instruction, three current JPEGs, three goal JPEGs and proprioception. Its reset RGB hashes match the prior constraint-controller record for each case. The participant parser validated each returned chunk, and the native workcell applied each row until the 1,200-step limit. The comparator's published limit was 360. [Replay script](probe.py)

```sh
PYTHONPATH=.:rc_sdk:.local/playground/cv413 "$HOME/Downloads/reality-check-practice/engine/.venv/bin/python" \
  -m evaluation.challengers.combined_transfer_probe.probe /tmp/combined-transfer-probe.json
```
