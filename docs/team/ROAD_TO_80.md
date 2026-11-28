# From a scored baseline to a general manipulation policy

Run 33 earned 6.40 on the portal. Its two public task scores were 50.27 and 0; the four hidden task scores were 0, 0.62, 0 and 0. With two public tasks weighted one each and four hidden tasks weighted 1.5 each, public scores of 100 and 100 still require an average of 73.33 across the hidden tasks to reach 80. A public fixture fix alone cannot justify a predicted portal score.

## Policy running on the arm

At episode start the current candidate parses the instruction and chooses the object, destination and order. Wrist and side views locate the object and fixture in the robot frame. The controller constructs a grasp and transports the object using inverse kinematics, updates its pose from fresh observations, then releases it. For a leaning bolt it can lay it down and regrasp. For a nut on edge it can tip it flat first. An action carries six increments to the commanded joint targets and a separate absolute opening. The competition engine checks release, rest, placement and the six-step hold independently.

The leading alternative is a goal expressed as geometric relationships. For example, move a block over another, centre their footprints, lower until supported, open and observe the release. A local solver could use the same relations across different objects and target positions. A threaded mechanism would additionally need evidence of angular **and** axial progress, a stable base and a way to regrasp through multiple turns. The public fixture tests a straight seating operation. Its score cannot verify those capabilities.

| Experiment | What to change | Decision evidence |
|---|---|---|
| Classical control | Freeze the current tray and fixture package. Measure post-regrasp part identity and seating error. | Fresh fixture cases 64–71 completed 7/8. The new and original tray policies returned identical scores on all four matched Mac cases. |
| Goal-driven geometry | Give the controller object/target relationships and short-horizon replanning. Compare with a fixed trajectory and hold. | Test a new relative target, a displaced support and previously unseen objects. Credit a released, stable placement. |
| Local FLUX specialist | Learn short recovery chunks from replayed simulator corrections, then return control to the geometric executor. Compare to direct FLUX, stationary and classical control using identical initial states. | Count recovered failures and lost successes per parent, action time, clamps and contacts. A lower action error alone earns no promotion. |
| Randomised demonstrations | Generate task, shape, pose, clutter and instruction variation; retain corrected applied actions and their parent identity. Add pairs with identical current pictures but different valid goals. | Split whole families and parents. Keep final cups/barbells unseen during tuning. Audit the actual frames and verify successful replay. |
| Isaac visual augmentation | Preserve camera extrinsics and geometry across appearance changes and record synchronized RGB/masks. | Compare matched images to MuJoCo, inspect small-object visibility, then test whether adding Isaac data improves a held-out MuJoCo rollout. |
| Independent verification | Run the exact policy and weights offline in the pinned image, then run the official practice bank with full episodes. | Vikkash and Kazy can compare gains against the accepted release before spending a portal run. |

## Research translated into tests

- **Distil privileged simulation into an RGB policy.** A 2026 study trained a state-informed teacher and an RGB policy for a physical nut-and-bolt task. Use simulation poses for labels and for failure diagnosis, keep the deployed inputs public, and evaluate the perception ceiling with a matched reference-localisation control. Our bolt-only comparison already identifies a seed fixed by better localisation and one that still fails with reference poses. [A Balanced Data Diet](https://arxiv.org/abs/2610.12465) · [Local paired comparison](../../evaluation/challengers/fixture/bolt_evidence/README.md)
- **Collect the states our controller actually visits during failures.** Fit on successful demonstrations versus the same data plus verified recovery segments. Label which object was grasped, whether it slipped, and whether the base was stable. Seed 3 is a useful wrong-part example and seed 71 shows the wrist disturbing a previously seated nut during the subsequent bolt regrasp. [IntervenGen](https://arxiv.org/abs/2405.01472) · [ViFailback](https://arxiv.org/abs/2512.02787)
- **Measure composition directly.** Replay the same initial state in both orders, and compare atom and whole-task completion. Keep a second split containing a new composition or shape, and use a goal-blind control to expose shortcuts. Report the number of independent starting scenes as well as windows. [ATOM-Bench](https://arxiv.org/abs/2606.16826) · [What Are We Actually Benchmarking in Robot Manipulation?](https://arxiv.org/abs/2606.04233)
- **Turn task relationships into motions.** Test a local solver over visible keypoints and spatial constraints with a current-image feedback loop. A language model can propose the relation offline. The official process must load locally and has a cumulative action-time budget. [ReKep](https://rekep-robot.github.io/) · [VoxPoser](https://voxposer.github.io/)
- **Isolate the effect of clutter.** Add a decoy on the same image plane and, separately, a physical obstacle in the motion path. Record wrong selections and unintended contacts independently. Use visual labels and feedback at the held-part alignment stage. [RoboPRO](https://arxiv.org/abs/2611.26971) · [Spatially Conditioned Diffusion Policy](https://arxiv.org/abs/2606.14535)

The [precision vision review](FIXTURE_VISION_RESEARCH.md) covers the sensors, errors and acceptance thresholds for part localisation. The [training data review](TRANSFER_RESEARCH.md) covers counterfactual checks, correction segments and split leakage. These authored tests model plausible transfer challenges. The organisers' hidden tasks and scores remain unknown ahead of submission.

## Sunday release

Keep one known deployable champion and immutable alternatives. The independent evaluator owns paired practice results. The learning owner owns FLUX exports, and the data owner owns parent splits, camera alignment and action labels. Sunday London milestones are the 10:30 feature freeze, 11:15 target accepted submission and 12:30 deadline.

### Decision after 128 native promotion episodes

The guarded candidate completed 23/32 fixtures and 13/32 tray tasks. Its mean public score of 49.16 would require an average 90.28 across hidden tasks to reach 80 if the public scores carried across. Unseen fixture gains were modest, with two gains and one lost completion. Keep the submission slot available. Improve the tray controller and test selection, placement and recovery across new grey shapes and compositions. The final seed bank stays sealed. [Native evidence](../../evaluation/challengers/fixture/evidence/promotion-native.json)

### Combined fastener policy

The combined native public means are 64.63 on tray and 57.66 on fixture. Under the portal weighting, reaching 80 with those two scores would require an average of 86.28 on the four hidden tasks. Fresh tray completions increased from 7/16 to 9/16, and both bin and stack instructions produced a stationary arm in an independent two-case probe. Keep this release available for container qualification. Route more supported instructions, then test the integrated result on unseen layouts. [Release evidence](../../evaluation/challengers/combined/README.md) · [Learned transfer comparison](../../training/learned_control/README.md)
