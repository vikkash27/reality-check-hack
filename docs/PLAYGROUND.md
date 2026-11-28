# Fastener playground

Open the [local playground](http://127.0.0.1:8771/) on the Mac running Docker Desktop. To start it from a team checkout with the participant pack imported, run `make playground`. This launches a dedicated simulator on port 18094 and the pinned VisionIK policy on 18095. The existing benchmark console uses a different simulator. To shut down, interrupt the playground UI and run `make playground-stop`.

Choose a task, seed and room, then reset. The wrist, left and right cameras show both the current scene and the desired end state. Step the policy, jog one joint, or change the gripper command. Repeating a reset with the same settings allows a controlled comparison of an undisturbed rollout and a deliberate fault. The simulation and scorer come from the supplied competition engine. The playground loads one scene at a time to fit Docker Desktop memory.

## Task coverage

| Task | What to inspect |
|---|---|
| Official bolt or washer to tray | Does the controller find the instructed part, grasp it, and release it inside the tray? |
| Official bolt and nut to fixture | Does it select the smaller bolt and align each part with its seat? |
| Team bolt insertion | Does the bolt end head-up and centered in its matching bore? |
| Team nut alignment | Does the nut seat flat with its flats aligned? |
| Team nut sorting | Does the nut reach the tray while the washer stays out? |
| Team ordered fixture | Does the nut reach its pocket before the smaller bolt is inserted, with the decoy excluded? |

The four [team task definitions](../configs/playground_tasks/fastener_skills.json) use the supplied parts, fixture and placement predicates. The [case matrix](../configs/evaluation.json) crosses four team tasks, four rooms and four seeds per room for 64 episodes. Reserve seeds 30000–39999 for evaluation. Keep the nut sorting and ordered fixture task definitions out of supervised training when assessing transfer to a new task. These are team-designed experiments. Only the portal measures hidden competition tasks.

## Run a repeatable comparison

Point the native runner at a dedicated playground engine and a dedicated policy instance. Running the matrix takes exclusive control of both endpoints, so use separate instances if someone is using the live UI. The example below uses the playground endpoints while the UI is idle. `RUNNER_PYTHON` should be the interpreter from the participant runner environment.

```sh
python3 -m evaluation.skill_matrix --screen \
  --engine http://127.0.0.1:18094 --policy http://127.0.0.1:18095 \
  --runner-python "$RUNNER_PYTHON" \
  --policy-revision 4437ceb9dcab7be8e8e52ee15bed89dd37d857a3 \
  --weights-revision ab823f483316f619f091c7a2201249b8ef1f5127 \
  --output .local/runs/kazy-team-screen
```

`--screen` runs one full-length episode per task across the four rooms. `--smoke` covers all 16 room/task pairs with a 16-step cap and checks the interface. Omit both flags to run all 64 full cases. Each mode saves official runner reports, commands, logs and journals by room under a new output directory. Compare candidates within the same mode on matching task, room, seed, engine version and step budget. Inspect per-task completions, regression cases and clamps alongside the mean.

## Train from a failed grasp

The [recorder](../data_pipeline/sim/playground.py) runs clean, delayed-close, missed-grasp, assisted-retry and blocked-grasp trials with the same scene seed. Each transition pairs pre-action wrist/left/right images and proprioception with the applied command and a simulator state hash. A terminal success and an exact replay qualify a trajectory for imitation. Failed episodes and deliberately faulty actions remain available for failure analysis. Only accepted clean and corrective intervals contribute action labels. All variants of a parent scene share a split.

The first [capture report](../data_pipeline/sim/evidence/playground_recovery_v1.json) includes 19 trials on five development seeds. A scripted retry recovered three missed bolt grasps. This provides training targets for retrying a bolt grasp. Nut seating, washer pickup and ordered placement each need their own successful demonstrations and held-out rollouts to establish transfer.

Choose [Recordings](http://127.0.0.1:8771/recordings) to compare the saved clean and disturbed trajectories at the same frame. The viewer shows when the gripper fault was injected, when the assisted retry started, and which steps qualified as imitation targets. The captured JPEGs live in the Mac's ignored data directory. After a fresh clone, run the recorder to populate it.

Compare two complete full-duration screens or matrices with `python3 -m evaluation.skill_matrix compare BASELINE/summary.json CANDIDATE/summary.json`. It pairs task, room and seed and lists exactly which completions were gained or lost. Kazy's submitted controller completed zero of four full [hard public cases](../evaluation/evidence/playground/kazy_pressure_screen.json) and zero of four full [team skill cases](../evaluation/evidence/playground/kazy_skill_screen.json). Most of these instructions deliberately exercise skills its bolt-to-tray controller does not implement.

### Record nut seating

The training-only nut teacher uses the simulator part pose to pinch two opposing flats, transport the nut, rotate to the nearest equivalent pocket orientation, and release it. The exported learner inputs are the current camera frames, instruction and arm state. Four of five consecutive development layouts started with a flat nut and produced scored, replay-verified placements. One started on edge and the teacher declined it. These [nut alignment results](../data_pipeline/sim/evidence/nut_alignment_v1.json) measure the privileged teacher.

```sh
"$ENGINE_PYTHON" -m data_pipeline.sim.record --task lab_nut_alignment \
  --seed 11001 --engine-dir .local/contestant-pack/engine \
  --out .local/playground/nut-demos --run-id nut_11001
"$ENGINE_PYTHON" -m data_pipeline.sim.imitation .local/playground/nut-demos/nut_11001 \
  --output .local/playground/nut-training
```

The exporter checks replay success and scores, pairs frame `t` with the command sent after frame `t`, computes joint increments from the change in the commanded target, and keeps the absolute gripper command. Development parents 11001, 11002 and 11003 went to training. Parent 11004 went to validation.
