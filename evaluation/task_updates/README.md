# Test an offline task update

A policy that learns a new goal can lose a previous one. This evaluator reads the simulator journals for a frozen policy and its proposed replacement. It reports new and lost placements on the same requests, and counts layouts where both goal variants succeed. It also counts new protective stops. The three supported contrasts are a change of target part, destination, or assembly order.

Preregister the cases before running the policies. In each pair, keep the robot state, part poses and current camera images fixed. Change the requested goal. Use separate parents for training, development and final confirmation. Keep the training manifest and model revisions with the experiment. The evaluator checks the supplied episode identities against the frozen cases; dataset provenance and model package verification belong to the training and runtime checks.

Run the scorer with the freeze and paired journals from the goal-contrast simulator runner. Select the family being added; all other supplied families measure retention. This example reuses the 24 completed simulator runs as a regression fixture.

```sh
mkdir -p .local/task-update-example
git show 785ce03:evaluation/challengers/goal_contrast_v2/freeze.json > .local/task-update-example/freeze.json
git show 785ce03:evaluation/challengers/goal_contrast_v2/evidence/paired.json > .local/task-update-example/paired.json
python3 -m evaluation.task_updates.score .local/task-update-example/freeze.json .local/task-update-example/paired.json --new-family source
python3 -m unittest discover -s tests -p test_task_updates.py
```

The recorded challenger completed both source requests on 0/2 layouts, both destinations on 1/2 and both assembly orders on 1/2. It gained one destination placement and lost zero prior placements. A hold or stop counts as a failed request. A missing attempt or mismatched start invalidates the panel. A clean placement requires released, settled goals, correct order and first contact, and no decoy contact or decoy movement above 10 mm. A successful switch also requires distinct applied commands. Partial-completion tasks require the separate evaluator that tracks the already-seated part from reset.

Run new candidates on fresh development layouts before using an untouched confirmation set. This diagnostic has no automatic submission action.
